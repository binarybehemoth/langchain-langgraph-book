"""A system prompt written per request from runtime context."""
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import (ModelRequest,
                                         dynamic_prompt)
from larch.models import scripted


@dataclass
class Ctx:                      # per-request data, not state
    customer: str


@dynamic_prompt
def shop_prompt(request: ModelRequest) -> str:
    base = request.system_message.text       # the static prompt
    ctx = request.runtime.context             # this request's Ctx
    return f"{base} The customer is {ctx.customer}."


model = scripted("Hello!", loop=True)
agent = create_agent(model, middleware=[shop_prompt],
                     system_prompt="You serve Larch & Lantern.",
                     context_schema=Ctx)
for who in ("Maya Ortiz", "Jonah Whitley"):
    agent.invoke({"messages": [("user", "Hi")]}, context=Ctx(who))
    print(model.last_turn.messages[0].content)   # received
