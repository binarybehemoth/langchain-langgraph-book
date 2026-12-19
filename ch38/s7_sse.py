"""From graph to browser: server-sent events with FastAPI."""
import asyncio
import threading
import time
from collections import Counter
from collections.abc import AsyncIterable

import httpx
import larch
import uvicorn
from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain.tools import tool
from larch import shop
from larch.models import call, scripted

from ch21.support_agent import build_agent
from ch38.s1_agent import ANSWER

URL = "http://127.0.0.1:21380/chat"
LOG: list[str] = []                       # what the server noticed


@tool
async def track_shipment(order_id: str) -> str:
    """Where the parcel of an order is now."""
    if not order_id.startswith("LL-"):
        raise ValueError(f"bad order id {order_id!r}")   # a bug
    await asyncio.sleep(0.3)              # a slow carrier, real time
    return shop.track_shipment(order_id)["status"]


app = FastAPI()


def to_event(part) -> ServerSentEvent | None:
    match part:                       # only what the page shows
        case {"type": "messages", "data": (msg, meta)} if (
                msg.text and meta["langgraph_node"] == "model"):
            return ServerSentEvent(data=msg.text, event="token")
        case {"type": "tools", "data": {"event": "tool-started",
                                        "tool_name": name}}:
            return ServerSentEvent(data=name, event="status")
    return None                           # the rest stays here

@app.get("/chat", response_class=EventSourceResponse)
async def chat(order: str) -> AsyncIterable[ServerSentEvent]:
    model = scripted(call("track_shipment", order_id=order),
                     ANSWER)
    agent = build_agent(model, tools=[track_shipment])
    ask = {"messages": [("user", f"Where is my order {order}?")]}
    modes = ["messages", "tools"]
    try:
        async for part in agent.astream(ask, stream_mode=modes,
                                        version="v2"):
            if event := to_event(part):
                yield event
        yield ServerSentEvent(data="", event="done")
    except Exception as e:                # log; send a note
        LOG.append(f"failed: {type(e).__name__}: {e}")
        yield ServerSentEvent(data="Try again.", event="failed")
    except asyncio.CancelledError:        # the browser has left
        LOG.append(f"canceled; model calls: {model.calls}")
        raise


def get(order: str, leave_after: int = 0) -> list[str]:
    lines = []                    # as a browser reads them
    with httpx.stream("GET", URL, params={"order": order}) as r:
        for line in r.iter_lines():
            lines.append(line)
            if leave_after and lines.count("") == leave_after:
                break                     # the tab is closed
    return lines


def note(n: int) -> str:                  # wait for the server's note
    for _ in range(300):
        if len(LOG) >= n:
            return "server: " + LOG[n - 1]
        time.sleep(0.01)
    return "server: (no note)"


larch.reset()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1",
                                       port=21380, log_level="warning"))
thread = threading.Thread(target=server.run)
thread.start()
while not server.started and thread.is_alive():
    time.sleep(0.01)
try:
    wire = get("LL-12006")
    print(*wire[:3], sep="\n")            # one event on the wire
    print(Counter(x[7:] for x in wire if x.startswith("event")))
    print(get("LL-12006", leave_after=1)[:2])
    print(note(1))
    print(get("12006")[-3:-1])
    print(note(2))
finally:
    server.should_exit = True             # stop the server
    thread.join()
print("server stopped:", not thread.is_alive())
