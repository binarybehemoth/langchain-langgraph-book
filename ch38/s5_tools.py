"""Tool events: started, finished, failed, and the call never made."""
import larch
from langchain.tools import tool
from larch.models import call, scripted
from larch.shop.tools import make_tools

from ch34.agent_graph import build
from ch38.s1_agent import ASK


@tool
def carrier_status(tracking: str) -> str:
    """Ask the carrier directly about a tracking code."""
    raise TimeoutError("the carrier did not answer in 5 s")


larch.reset()
tools = make_tools(names=["get_order"])
calls = [call("get_order", order_id="LL-99999"),
         call("track_parcel", order_id="LL-12006"),
         call("carrier_status", tracking="PP5895484918")]
graph = build(scripted(calls), [*tools, carrier_status])
config = {"max_concurrency": 1}               # one call at a time
try:
    for part in graph.stream(ASK, config, stream_mode="tools",
                             version="v2"):
        e, out = part["data"], part["data"].get("output")
        print(f"{e['event']:14}{e['tool_call_id'][-4:]}",
              e.get("tool_name") or getattr(out, "status", None)
              or e["message"])
except TimeoutError as err:
    print("run failed:", err)
