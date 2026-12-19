"""Short questions go to a cheaper model, for one call only."""
import larch
from langchain.agents.middleware import (ModelRequest,
                                         wrap_model_call)
from langchain.messages import SystemMessage
from larch.models import call, scripted

from ch21.support_agent import build_agent

MINI = scripted("On Saturdays we answer from 09:00 to 17:00 PT.",
                model_name="larch-mini")


@wrap_model_call
def route(request: ModelRequest, handler):
    last = request.messages[-1]
    if last.type == "human" and len(last.text.split()) <= 6:
        brief = SystemMessage("Answer in one sentence.")
        request = request.override(model=MINI, tools=[],
                                   system_message=brief)
    return handler(request)


larch.reset()
main = scripted(call("get_order", order_id="LL-10423"),
                "Your Spark 2 Stove is covered; I can refund it.")
agent = build_agent(main, middleware=[route])
for ask in ("Are you open on Saturday?",
            "The stove in my order LL-10423 arrived broken."):
    out = agent.invoke({"messages": [("user", ask)]})
    print([m.type for m in out["messages"]], "answered by",
          out["messages"][-1].response_metadata["model_name"])
for m in (main, MINI):
    print(f"{m.model_name}: {m.calls} call(s), the last with",
          f"{m.last_turn.input_tokens:,} input tokens")
