"""The agent graph on a scripted model that never stops."""
import larch
from larch.models import call, scripted

from ch34.agent_graph import build

larch.reset()
looping = scripted(call("track_shipment", order_id="LL-12006"),
                   loop=True)                 # never answers
graph = build(looping)
ask = {"messages": [("user", "Has LL-12006 moved?")]}
out = graph.invoke(ask, {"recursion_limit": 8})
print([m.type for m in out["messages"]])
print(looping.calls, "model calls; the last message:")
print(" ", out["messages"][-1].text)
print("the last call began with a",
      looping.last_turn.messages[0].type, "message")
