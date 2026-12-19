"""A streamed tool call: the chunks and their running sum."""
import larch
from larch.models import call, scripted
from larch.shop.tools import make_tools

larch.reset()
model = scripted(call("track_shipment", order_id="LL-12006"))
tools = make_tools(names=["track_shipment"])
total = None
for chunk in model.bind_tools(tools).stream("Where is LL-12006?"):
    total = chunk if total is None else total + chunk
    for p in chunk.tool_call_chunks:
        print(p["index"], p["name"], p["id"], repr(p["args"]))
        print("    sum so far:", total.tool_calls[0]["args"])
print("last:", chunk.chunk_position, repr(chunk.content),
      total.usage_metadata["total_tokens"], "tokens")
