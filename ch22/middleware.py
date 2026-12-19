"""Three middleware for the support agent: a token budget, an
audit log and a tool gate (Chapter 22; used in 27, 28 and 63)."""
import operator
from collections.abc import Callable, Collection, Mapping
from typing import Annotated, Any, NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware import (AgentMiddleware,
                                         hook_config)
from langchain.messages import AIMessage, ToolMessage
from larch import clock               # the virtual clock (3.4)

__all__ = ["AuditLog", "BudgetState", "TokenBudget", "ToolGate"]
Sink = Callable[[dict], None]


class BudgetState(AgentState):
    tokens_used: NotRequired[Annotated[int, operator.add]]


class TokenBudget(AgentMiddleware):
    """End the run once the conversation has used max_tokens."""

    state_schema = BudgetState

    def __init__(self, max_tokens: int = 20_000, message: str =
                 "I have to stop here: the budget for this "
                 "conversation is used up.") -> None:
        super().__init__()
        self.max_tokens, self.message = max_tokens, message

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime) -> dict | None:
        if state.get("tokens_used", 0) >= self.max_tokens:
            return {"jump_to": "end",
                    "messages": [AIMessage(self.message)]}
        return None

    def after_model(self, state, runtime) -> dict | None:
        ai = next(m for m in reversed(state["messages"])
                  if m.type == "ai")
        usage = ai.usage_metadata or {}
        return {"tokens_used": usage.get("total_tokens", 0)}


class AuditLog(AgentMiddleware):
    """One event per model call and per tool call, in order."""

    def __init__(self, sink: Sink | None = None) -> None:
        super().__init__()
        self.events: list[dict] = []
        self.sink = sink or self.events.append

    def wrap_model_call(self, request, handler):
        start = clock.elapsed()
        response = handler(request)
        self.log_model(response.result[0], start)
        return response

    def wrap_tool_call(self, request, handler):
        start = clock.elapsed()
        result = handler(request)
        self.log_tool(request.tool_call, result, start)
        return result

    def log_model(self, ai: AIMessage, start: float) -> None:
        usage = ai.usage_metadata or {}
        model = ai.response_metadata.get("model_name")
        self.sink({"kind": "model", "model": model,
                   "tokens": usage.get("total_tokens", 0),
                   "calls": [c["name"] for c in ai.tool_calls],
                   "seconds": round(clock.elapsed() - start, 2)})

    def log_tool(self, call: dict, result: Any, start: float
                 ) -> None:
        self.sink({"kind": "tool", "tool": call["name"],
                   "args": call["args"],
                   "status": getattr(result, "status", "command"),
                   "seconds": round(clock.elapsed() - start, 2)})

    async def awrap_model_call(self, request, handler):
        start = clock.elapsed()
        response = await handler(request)
        self.log_model(response.result[0], start)
        return response

    async def awrap_tool_call(self, request, handler):
        start = clock.elapsed()
        result = await handler(request)
        self.log_tool(request.tool_call, result, start)
        return result


class ToolGate(AgentMiddleware):
    """Offer and run only the tools the caller's role may use."""

    def __init__(self, roles: Mapping[str, Collection[str]]):
        super().__init__()
        self.roles = {r: frozenset(n) for r, n in roles.items()}

    def allowed(self, runtime) -> frozenset[str]:
        role = getattr(runtime.context, "role", "customer")
        return self.roles.get(role, frozenset())

    def wrap_model_call(self, request, handler):
        ok = self.allowed(request.runtime)
        tools = [t for t in request.tools
                 if getattr(t, "name", None) in ok]
        return handler(request.override(tools=tools))

    def wrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        if name in self.allowed(request.runtime):
            return handler(request)
        return ToolMessage(
            f"permission_denied: {name} is not available here",
            tool_call_id=request.tool_call["id"], name=name,
            status="error")

    async def awrap_model_call(self, request, handler):
        ok = self.allowed(request.runtime)
        tools = [t for t in request.tools
                 if getattr(t, "name", None) in ok]
        return await handler(request.override(tools=tools))

    async def awrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        if name in self.allowed(request.runtime):
            return await handler(request)
        return ToolMessage(
            f"permission_denied: {name} is not available here",
            tool_call_id=request.tool_call["id"], name=name,
            status="error")
