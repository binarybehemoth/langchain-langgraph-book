"""The support agent's guardrails (Chapter 28; used by 63).

guardrails(shop) returns the stack, outermost first. Every class
has sync and async hooks, so the stack works under invoke, stream,
ainvoke and astream.
"""
import re
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware, ModelCallLimitMiddleware,
    ModelRefusalMiddleware, PIIMiddleware, after_agent,
    before_agent)
from langchain.chat_models import BaseChatModel
from langchain.messages import AIMessage, HumanMessage
from langchain.messages import ToolMessage
from langchain_core.exceptions import ModelRefusalError
from larch import shop as shops
from larch.shop import Shop
from pydantic import BaseModel

from ch22.middleware import AuditLog, TokenBudget

__all__ = ["SAY", "MAIL", "Rule", "words", "typed", "identity",
           "recipient", "Rules", "short_input", "Verdict",
           "Judge", "said_no", "AddressFilter", "SoftBudget",
           "for_customer", "Refused", "guardrails"]


@before_agent(can_jump_to=["end"])
def short_input(state, runtime) -> dict | None:
    """Answer a message over 2,000 characters without a model."""
    if len(state["messages"][-1].text) > 2_000:
        return {"jump_to": "end",
                "messages": [AIMessage(SAY["long"])]}
    return None


MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
Rule = Callable[[Shop, str, dict, str], str | None]


def words(state: dict) -> str:
    """What the customer wrote in this conversation."""
    return "\n".join(m.text for m in state["messages"]
                     if m.type == "human")


def typed(text: str) -> set[str]:
    """The email addresses in a text, lower case."""
    return {a.lower() for a in MAIL.findall(text)}


def identity(shop: Shop, name: str, args: dict, said: str
             ) -> str | None:
    """A refund or a return needs the order owner's address."""
    if name not in ("refund_order", "create_return"):
        return None
    rows = shop.query("SELECT email FROM orders WHERE "
                      "order_id = ?", args.get("order_id"))
    if not rows or rows[0]["email"].lower() in typed(said):
        return None             # unknown order: the tool says so
    return ("identity: this order belongs to another email "
            "address. Please give the email on the order.")


def recipient(shop: Shop, name: str, args: dict, said: str
              ) -> str | None:
    """Mail goes only to a customer's address they typed."""
    if name != "send_email":
        return None
    to = str(args.get("to", "")).lower()
    if to in typed(said) and shop.query(
            "SELECT 1 FROM customers WHERE email = ?", to):
        return None
    return ("recipient: email can go only to the customer's own "
            "address, so nothing was sent.")


class Rules(AgentMiddleware):
    """Ask each rule before a tool runs; the first no wins."""

    def __init__(self, shop: Shop | None, *rules: Rule) -> None:
        super().__init__()
        self.shop, self.rules = shop, rules

    def refusal(self, request) -> ToolMessage | None:
        call, said = request.tool_call, words(request.state)
        shop = self.shop or shops.default()
        for rule in self.rules:
            why = rule(shop, call["name"], call["args"], said)
            if why:
                return ToolMessage(why, tool_call_id=call["id"],
                                   name=call["name"],
                                   status="error")
        return None

    def wrap_tool_call(self, request, handler):
        return self.refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self.refusal(request) or await handler(request)


class Verdict(BaseModel):
    """What the judge returns for one draft."""
    score: float
    passed: bool
    reasoning: str


class Judge(AgentMiddleware):
    """After a tool said no, a second model checks each draft
    against what the tool said: one retry, then SAY["judge"]."""

    AGAIN = HumanMessage("That draft contradicts the tool "
                         "result. Write the answer again.")

    def __init__(self, model: BaseChatModel, *,
                 fail_open: bool = False) -> None:
        super().__init__()
        self.model = model.with_structured_output(Verdict)
        self.fail_open = fail_open    # if the judge itself fails

    def prepare(self, request) -> tuple[Any, list[str]]:
        refusals = said_no(request.messages)
        if refusals:                  # stream nothing unjudged
            quiet = request.model.model_copy(
                update={"tags": ["nostream"]})
            request = request.override(model=quiet)
        return request, refusals

    def passes(self, draft: str, refusals: list[str]) -> bool:
        ask = f"Answer: {draft}\nReference: {' '.join(refusals)}"
        try:
            return self.model.invoke(ask).passed
        except Exception:             # timeout, outage, bad JSON
            return self.fail_open

    def wrap_model_call(self, request, handler):
        request, refusals = self.prepare(request)
        for _ in range(2):
            response = handler(request)
            draft = response.result[-1]
            if draft.tool_calls or not refusals or self.passes(
                    draft.text, refusals):
                return response
            request = request.override(messages=[
                *request.messages, draft, self.AGAIN])
        return AIMessage(SAY["judge"])

    async def awrap_model_call(self, request, handler):
        request, refusals = self.prepare(request)
        for _ in range(2):
            response = await handler(request)
            draft = response.result[-1]
            if draft.tool_calls or not refusals or self.passes(
                    draft.text, refusals):
                return response
            request = request.override(messages=[
                *request.messages, draft, self.AGAIN])
        return AIMessage(SAY["judge"])


def said_no(messages: list) -> list[str]:
    """The tool errors since the customer's last message."""
    out: list[str] = []
    for m in reversed(messages):
        if m.type == "human":
            break
        if m.type == "tool" and m.status == "error":
            out.append(m.text)
    return out[::-1]


class AddressFilter(AgentMiddleware):
    """Tool results reach the model without any email address
    but those the customer typed."""

    def hide(self, request, result: Any) -> Any:
        if not isinstance(result, ToolMessage):
            return result
        own = typed(words(request.state))
        text = MAIL.sub(lambda m: m[0] if m[0].lower() in own
                        else "[REDACTED_EMAIL]", result.text)
        return result.model_copy(update={"content": text})

    def wrap_tool_call(self, request, handler):
        return self.hide(request, handler(request))

    async def awrap_tool_call(self, request, handler):
        return self.hide(request, await handler(request))


class SoftBudget(TokenBudget):
    """Work asked for under the budget is finished and reported;
    tool calls asked for past it are refused; at hard, the end."""

    def __init__(self, soft: int = 20_000,
                 hard: int | None = None) -> None:
        super().__init__(hard or 2 * soft, SAY["limit"])
        self.soft = soft

    def refusal(self, request) -> ToolMessage | None:
        ai = next(m for m in reversed(request.state["messages"])
                  if m.type == "ai")
        used = request.state.get("tokens_used", 0)
        before = used - (ai.usage_metadata or {}).get(
            "total_tokens", 0)        # spent before this reply
        if before < self.soft:
            return None
        call = request.tool_call
        return ToolMessage(SAY["budget"], tool_call_id=call["id"],
                           name=call["name"], status="error")

    def wrap_tool_call(self, request, handler):
        return self.refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self.refusal(request) or await handler(request)


FOR_DEVELOPERS = re.compile(r"model call (limits exceeded|failed)"
                            r"|tool call limit reached", re.I)


@after_agent
def for_customer(state, runtime) -> dict | None:
    """Replace a limit's developer text by the shop's sentence."""
    last = state["messages"][-1]
    if last.type == "ai" and FOR_DEVELOPERS.search(last.text):
        return {"messages": [AIMessage(SAY["limit"], id=last.id)]}
    return None


SAY = {  # every sentence a guardrail may say to a customer
    "long": "Please send a shorter message: 2,000 characters "
            "at most.",
    "limit": "I could not finish this here. A colleague will "
             "reply by email within one business day.",
    "budget": "budget: this conversation has reached its limit "
              "for lookups and actions. A colleague can help.",
    "judge": "I want to get this right, so a colleague will "
             "check it and reply within one business day.",
    "refused": "I cannot help with this request here. A "
               "colleague will reply within one business day.",
}


class Refused(AgentMiddleware):
    """A refusal the model reports becomes SAY["refused"]."""

    def wrap_model_call(self, request, handler):
        try:
            return handler(request)
        except ModelRefusalError:
            return AIMessage(SAY["refused"])

    async def awrap_model_call(self, request, handler):
        try:
            return await handler(request)
        except ModelRefusalError:
            return AIMessage(SAY["refused"])


def guardrails(shop: Shop | None = None, *,
               judge: BaseChatModel | None = None,
               soft: int = 20_000) -> list[AgentMiddleware]:
    """The support agent's guardrails, outermost first."""
    return [
        AuditLog(),           # wraps all: logs refused calls too
        for_customer,         # its after_agent runs last
        short_input,          # before any model call is counted
        Refused(),            # catches what the next one raises
        *([Judge(judge)] if judge else []),  # never a refusal
        ModelRefusalMiddleware(),
        ModelCallLimitMiddleware(run_limit=10),  # loop fuse
        SoftBudget(soft),     # tokens per conversation
        Rules(shop, identity, recipient),   # every tool call
        PIIMiddleware("credit_card", strategy="mask"),  # input
        AddressFilter(),      # innermost: first to see a result
    ]
