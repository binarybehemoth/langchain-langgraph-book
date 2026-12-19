from typing import Literal

import larch
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from larch.models import scripted
from pydantic import BaseModel


class Triage(BaseModel):
    category: Literal["delivery", "return", "refund", "defect",
                      "product", "account", "loyalty", "other"]
    urgency: Literal["low", "normal", "high", "urgent"]
    order_id: str | None = None


larch.reset()
model = scripted(                   # a bad call, then a good one
    {"category": "broken stove", "urgency": "high"},
    {"category": "defect", "urgency": "high",
     "order_id": "LL-10423"})
agent = create_agent(model, [],
                     response_format=ToolStrategy(Triage))
result = agent.invoke({"messages": [
    ("user", "Spark 2 igniter stopped clicking (LL-10423).")]})

print([m.type for m in result["messages"]])
print(result["messages"][2].content[:58])   # the retry note
print(repr(result["structured_response"]))
print("model calls:", model.calls)
print(type(agent).__name__, list(agent.get_graph().nodes))
