"""The model searches a catalog of hidden tools (23.4.2)."""
import warnings

import larch
from langchain.agents.middleware import (
    BM25ToolRetriever, ToolSearchMiddleware)
from larch.models import call, scripted
from larch.shop.tools import SUPPORT_NAMES, many

from ch21.support_agent import build_agent

larch.reset()
forty = many(40)
hidden = [t.name for t in forty if t.name not in SUPPORT_NAMES]
with warnings.catch_warnings(record=True) as caught:
    search = ToolSearchMiddleware(
        retriever=BM25ToolRetriever(k=3), searchable_tools=hidden)
warning = caught[-1]
print(type(warning.message).__name__ + ":",
      str(warning.message).split(". ")[0][15:])

model = scripted(
    call("tool_search", query="carrier pickup for parcel"),
    call("schedule_pickup", order_id="LL-10423", date="12-04"),
    "Booked.")
agent = build_agent(model, tools=forty, middleware=[search])
out = agent.invoke({"messages": [("user", "Can a courier collect "
                                  "my return? LL-10423")]})
print("found:", *out["messages"][2].artifact)  # the names
print("tools on the last call:", len(model.last_turn.tools))
