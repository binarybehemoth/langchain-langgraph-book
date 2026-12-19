"""The supervisor graph on a two-part request, router scripted."""
import larch
from larch.models import scripted

from ch43.supervisor_graph import build

larch.reset()
router = scripted(                      # the supervisor's choices
    {"next": "money", "task": "Refund the broken stove on order "
     "LL-10423 for maya.ortiz@fernmail.example."},
    {"next": "catalog", "task": "Is STV-3310 in stock?"},
    {"next": "FINISH", "task": ""})
graph = build(router=router)
out = graph.invoke({"messages": [("user",
    "My stove from LL-10423 is broken: refund it. Is a new one "
    "in stock? maya.ortiz@fernmail.example")]})
for m in out["messages"]:
    print(f"{m.type:5} {m.name or '':7} {m.text[:46]}...")
print("rounds:", out["rounds"], "| router calls:", router.calls)
