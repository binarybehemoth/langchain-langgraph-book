"""The support agent as the Agent Server runs it."""
from dataclasses import dataclass

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware import ToolCallRequest

from ch21.support_agent import build_agent


@dataclass
class Settings:
    """What an assistant may change without a release."""
    free_up_to: float = 0.0       # USD paid without a person


def needs_person(request: ToolCallRequest) -> bool:
    amount = request.tool_call["args"].get("amount") or 0
    return amount > request.runtime.context.free_up_to


graph = build_agent(                # no checkpointer, no store
    context_schema=Settings,
    middleware=[HumanInTheLoopMiddleware(interrupt_on={
        "refund_order": {
            "allowed_decisions": ["approve", "reject"],
            "when": needs_person}})])
