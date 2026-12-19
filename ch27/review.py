"""Shared by the listings of Chapter 27: the reviewer's context,
the signature, the rule for pausing, the agent of scenario S3."""
from dataclasses import dataclass
from pathlib import Path

from langchain.agents.middleware import (AgentMiddleware,
                                         HumanInTheLoopMiddleware)
from langgraph.checkpoint.memory import InMemorySaver
from larch.models import call, scripted

from ch21.support_agent import build_agent

BOOK = Path(__file__).resolve().parents[3]
SCRATCH = BOOK / "build" / "scratch"
ASK = {"messages": [("user", "The pole hub of my Summit 3 tent "
                     "cracked. I want a refund. LL-10877, "
                     "jonah.whitley@quartzpost.example")]}
TENT = call("refund_order", order_id="LL-10877", amount=349.0,
            reason="cracked pole hub")


@dataclass(frozen=True)
class Ctx:
    reviewer: str | None = None     # a staff id, from the login


class Signature(AgentMiddleware):    # signed by the reviewer
    def wrap_tool_call(self, request, handler):
        tool_call = request.tool_call
        if tool_call["name"] != "refund_order":
            return handler(request)
        args = {k: v for k, v in tool_call["args"].items()
                if k != "approved_by"}       # the model's guess
        who = getattr(request.runtime.context, "reviewer", None)
        if who:                              # who decided
            args["approved_by"] = who
        return handler(request.override(
            tool_call={**tool_call, "args": args}))


def over_100(request) -> bool:     # refunds that need approval
    return request.tool_call["args"].get("amount", 0) > 100


GATE = {"refund_order": {"allowed_decisions": ["approve", "edit",
                                               "reject"],
                         "when": over_100}}


def build(*script, gate=GATE, saver=None, tools=None, extra=(),
          **options):
    """The support agent on a scripted model, gated and signed."""
    hitl = HumanInTheLoopMiddleware(gate, **options)
    return build_agent(scripted(*script), tools=tools,
                       middleware=[hitl, Signature(), *extra],
                       checkpointer=saver or InMemorySaver(),
                       context_schema=Ctx)
