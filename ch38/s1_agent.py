"""The graph of this chapter: the hand-built agent of 34.4."""
import larch
from langchain.tools import tool
from langgraph.config import get_stream_writer
from larch import shop
from larch.models import call, scripted

from ch34.agent_graph import build

ASK = {"messages": [("user", "Where is my order LL-12006?")]}
ANSWER = "It is late: last seen in Salt Lake City on November 23."

@tool
def track_shipment(order_id: str) -> str:
    """Where the parcel of an order is now."""
    get_stream_writer()({"step": "asking the carrier"})  # custom
    info = shop.track_shipment(order_id)
    return f"{info['status']}, late: {info['late']}"

def agent(**kwargs):
    larch.reset()                         # script, clock rewind
    model = scripted(call("track_shipment", order_id="LL-12006"),
                     ANSWER)
    return build(model, [track_shipment], **kwargs)
