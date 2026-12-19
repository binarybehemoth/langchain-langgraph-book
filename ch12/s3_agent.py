"""The agent of 12.3: a shipment lookup that reports progress."""
import larch
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from larch import clock, shop
from larch.models import call, scripted

ASK = {"messages": [("user", "Where is my order LL-12006?")]}


@tool
def track_shipment(order_id: str, runtime: ToolRuntime) -> str:
    """Where the parcel of an order is now."""
    write = runtime.stream_writer       # custom stream parts
    write({"step": "asking the carrier", "pct": 10})
    clock.sleep(2.0)                    # the carrier is slow
    info = shop.track_shipment(order_id)
    write({"step": "reading the scans", "pct": 80})
    for scan in info["events"][-2:]:    # output, piece by piece
        runtime.emit_output_delta(scan["location"])
    days = info["days_since_last_event"]
    return f"{info['status']}, no scan for {days} days"


def build_agent():
    larch.reset()
    model = scripted(call("track_shipment", order_id="LL-12006"),
                     "Late: in Salt Lake City since November 23.")
    return create_agent(model, [track_shipment])
