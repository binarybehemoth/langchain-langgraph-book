"""One graph on Pregel directly, and again as a StateGraph."""
from collections import Counter

from typing_extensions import TypedDict

import larch
from langgraph.channels import EphemeralValue, LastValue
from langgraph.graph import START, StateGraph
from langgraph.pregel import NodeBuilder, Pregel
from larch import shop

def status(order_id: str) -> str:
    return shop.track_shipment(order_id)["status"]

def reply(status: str) -> str:
    return f"Your parcel is {status.replace('_', ' ')}."

low = Pregel(
    nodes={"look_up": NodeBuilder().subscribe_only("order_id")
                      .do(status).write_to("status"),
           "tell": NodeBuilder().subscribe_only("status")
                   .do(reply).write_to("reply")},
    channels={"order_id": EphemeralValue(str),
              "status": LastValue(str), "reply": LastValue(str)},
    input_channels="order_id", output_channels="reply")

class Order(TypedDict, total=False):
    order_id: str
    status: str
    reply: str

high = (StateGraph(Order)
        .add_node("look_up",
                  lambda s: {"status": status(s["order_id"])})
        .add_node("tell", lambda s: {"reply": reply(s["status"])})
        .add_edge(START, "look_up").add_edge("look_up", "tell")
        .compile())

larch.reset()
for graph, data in ((low, "LL-12006"),
                    (high, {"order_id": "LL-12006"})):
    out = graph.invoke(data)
    text = out if isinstance(out, str) else out["reply"]
    print(type(graph).__name__, "| a Pregel:",
          isinstance(graph, Pregel), "|", text)
    kinds = Counter(type(c).__name__
                    for c in graph.channels.values())
    print("  channels:", ", ".join(f"{k} {n}" for k, n in
                                   sorted(kinds.items())))
    for name, node in graph.nodes.items():
        print(f"  {name:10}{type(node).__name__} {node.triggers}")
