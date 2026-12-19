"""The reader leaves after 0.3 s: what happens to the run?

A graph first -> slow (1 s, async, its effect at the end) ->
END behind three routes: an event stream with `updates` only,
one with `messages` and `updates`, and a plain JSON route. The
client gives up after 0.3 s of silence; 1.2 s later the file
reads the thread, then resumes it with ainvoke(None, config)
and counts how often the effect of `slow` happened in all.
"""
import asyncio
import logging
import time
from collections import Counter

import httpx
from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.config import get_config
from larch.show import table

from ch55.serve import running

effects: Counter = Counter()        # thread id -> effects done
first_try: dict[str, str] = {}


async def first(state: MessagesState) -> dict:
    return {"messages": [("ai", "looked up the order")]}


async def slow(state: MessagesState) -> dict:
    tid = get_config()["configurable"]["thread_id"]
    try:
        await asyncio.sleep(1.0)        # a slow service call
    except asyncio.CancelledError:
        first_try.setdefault(tid, "stopped")
        raise
    first_try.setdefault(tid, "finished")
    effects[tid] += 1                   # the effect happened
    return {"messages": [("ai", "refunded")]}


builder = StateGraph(MessagesState)
builder.add_node("first", first)
builder.add_node("slow", slow)
builder.add_edge(START, "first")
builder.add_edge("first", "slow")
builder.add_edge("slow", END)
graph = builder.compile(checkpointer=InMemorySaver())
app = FastAPI()
ASK = {"messages": [("user", "Refund my stove, please.")]}


def config(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}}


@app.post("/stream/{tid}", response_class=EventSourceResponse)
async def stream(tid: str, modes: str):
    async for part in graph.astream(
            ASK, config(tid), stream_mode=modes.split(","),
            version="v2"):
        yield ServerSentEvent(event=part["type"], data={})


@app.post("/wait/{tid}")
async def wait(tid: str) -> dict:
    out = await graph.ainvoke(ASK, config(tid))
    return {"answer": out["messages"][-1].text}


TRIES = [("stream, updates", "a", "/stream/a?modes=updates"),
         ("stream, messages+updates", "b",
          "/stream/b?modes=messages,updates"),
         ("plain JSON request", "c", "/wait/c")]
logging.disable(logging.WARNING)
rows = []
with (running(app, 21551) as url,
      httpx.Client(base_url=url) as http):
    for name, tid, path in TRIES:
        try:
            http.post(path, timeout=0.3)    # the reader leaves
        except httpx.TimeoutException:
            pass
        time.sleep(1.2)
        rows.append([name, first_try[tid],
                     str(graph.get_state(config(tid)).next)])
for row, (_, tid, _) in zip(rows, TRIES):
    asyncio.run(graph.ainvoke(None, config(tid)))   # resume
    row.append(effects[tid])
table(rows, ["reader left", "slow", "next", "effects"])
