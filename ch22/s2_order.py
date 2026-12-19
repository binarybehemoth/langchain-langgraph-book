"""Two middleware that log every hook, around one run (S1)."""
import itertools

import larch
from langchain.agents.middleware import AgentMiddleware
from larch.models import call, scripted

from ch21.support_agent import build_agent

LOG: list[tuple[str, str]] = []      # (hook, what happened)


class Trace(AgentMiddleware):
    def __init__(self, tag: str) -> None:
        super().__init__()
        self.tag = tag

    @property
    def name(self) -> str:           # two instances, two names
        return f"Trace{self.tag}"

    def before_agent(self, state, runtime):
        LOG.append(("before_agent", self.tag))

    def before_model(self, state, runtime):
        LOG.append(("before_model", self.tag))

    def wrap_model_call(self, request, handler):
        LOG.append(("wrap_model_call", self.tag + ">"))
        response = handler(request)          # the model runs here
        LOG.append(("wrap_model_call", "<" + self.tag))
        return response

    def after_model(self, state, runtime):
        LOG.append(("after_model", self.tag))

    def wrap_tool_call(self, request, handler):
        LOG.append(("wrap_tool_call", self.tag + ">"))
        result = handler(request)            # the tool runs here
        LOG.append(("wrap_tool_call", "<" + self.tag))
        return result

    def after_agent(self, state, runtime):
        LOG.append(("after_agent", self.tag))


larch.reset()
model = scripted(call("track_shipment", order_id="LL-12006"),
                 "Your parcel is late; I have asked for a trace.")
agent = build_agent(model, middleware=[Trace("A"), Trace("B")])
agent.invoke({"messages": [("user", "Where is LL-12006?")]})
for hook, group in itertools.groupby(LOG, key=lambda e: e[0]):
    print(f"{hook:16}", " ".join(what for _, what in group))
