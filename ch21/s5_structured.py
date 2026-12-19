"""The support agent with a typed final answer, two strategies."""
from typing import Literal

import larch
from langchain.agents.structured_output import ToolStrategy
from larch.models import call, scripted
from pydantic import BaseModel

from ch21.support_agent import build_agent


class Verdict(BaseModel):
    order_id: str
    status: Literal["on_time", "late", "delivered"]


ASK = {"messages": [("user", "Where is my order LL-12006? "
                     "sofia.brandt@mailhaven.example")]}
for fmt in (Verdict, ToolStrategy(Verdict)):
    larch.reset()
    model = scripted(call("track_shipment", order_id="LL-12006"),
                     {"order_id": "LL-12006", "status": "late"})
    out = build_agent(model, response_format=fmt).invoke(ASK)
    print(getattr(fmt, "__name__", type(fmt).__name__),
          [m.type for m in out["messages"]])
    print("   ->", repr(out["structured_response"]))
    print("   last message:", out["messages"][-1].text[:44])
    t = model.last_turn                     # the second call
    print("  ", len(t.tools), "tools, tool_choice", t.tool_choice)
