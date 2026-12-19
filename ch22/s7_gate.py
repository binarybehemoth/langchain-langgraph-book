"""Hiding a tool is not access control; ToolGate is (S2)."""
from dataclasses import dataclass

import larch
from langchain.agents.middleware import wrap_model_call
from larch.models import call, scripted
from larch.shop.tools import SUPPORT_NAMES

from ch21.support_agent import build_agent
from ch22.middleware import ToolGate


@dataclass
class Ctx:
    role: str                     # from the login, not the model


@wrap_model_call
def hide_refund(request, handler):
    return handler(request.override(tools=[
        t for t in request.tools if t.name != "refund_order"]))


ROLES = {"customer": set(SUPPORT_NAMES) - {"refund_order"},
         "agent": set(SUPPORT_NAMES)}
GATE = ToolGate(ROLES)
ASK = {"messages": [("user", "Refund my stove, LL-10423.")]}
REFUND = call("refund_order", order_id="LL-10423", amount=54.0,
              reason="defective")
for mw, role in [(hide_refund, "customer"), (GATE, "customer"),
                 (GATE, "agent")]:
    larch.reset()
    model = scripted(REFUND, "Done.")
    bot = build_agent(model, middleware=[mw], context_schema=Ctx)
    out = bot.invoke(ASK, context=Ctx(role))
    print(mw.name, role, len(model.last_turn.tools), "tools")
    print("  ", out["messages"][2].text[:58])
