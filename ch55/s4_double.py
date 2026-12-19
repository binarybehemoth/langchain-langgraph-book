"""Two messages on one thread, 0.15 s apart, under five rules.

Sofia asks about LL-12006, then corrects herself while the
carrier's answer (0.3 s) is on its way. `none` calls the graph
twice with no rule; the other four go through Runs.start.
Thread: H human, C a model reply with tool calls, T a tool
result, E an error result, A an answer; `open` counts tool
calls that have no result in the thread.
"""
import asyncio

import larch
from ch05.s1_task import SYSTEM
from ch34 import agent_graph
from fastapi import HTTPException
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from larch import shop
from larch.show import table

from ch55.runs import STRATEGIES, Runs

THREAD = {"configurable": {"thread_id": "sofia-1"}}


@tool
async def track_shipment(order_id: str) -> dict:
    """Track an order's parcel: carrier, status, scans, ETA."""
    await asyncio.sleep(0.3)                # a slow carrier
    return shop.track_shipment(order_id)


def letter(m) -> str:
    if m.type == "tool":
        return "E" if m.status == "error" else "T"
    if m.type == "human":
        return "H"
    return "C" if m.tool_calls else "A"


def letters(history: list) -> tuple[str, int]:
    """The thread in letters, and the number of open calls."""
    done = {m.tool_call_id for m in history if m.type == "tool"}
    calls = {c["id"] for m in history
             for c in getattr(m, "tool_calls", [])}
    return " ".join(map(letter, history)), len(calls - done)


async def trial(strategy: str) -> list:
    larch.reset()
    graph = agent_graph.build(
        tools=[track_shipment], system_prompt=SYSTEM,
        checkpointer=InMemorySaver())
    runs = Runs(graph)

    async def send(text: str, after: float = 0.0):
        await asyncio.sleep(after)
        if strategy == "none":                # no rule at all
            return await graph.ainvoke(
                {"messages": [("user", text)]}, THREAD)
        return await runs.start(THREAD, text, strategy)

    two = await asyncio.gather(
        send("Where is my order LL-12006?"),
        send("Sorry, I meant LL-10423. Where is it?", after=0.15),
        return_exceptions=True)
    got = ["canceled" if r is None else
           f"HTTP {r.status_code}" if isinstance(r, HTTPException)
           else "answer" for r in two]
    state = await graph.aget_state(THREAD)
    thread, still_open = letters(state.values["messages"])
    return [strategy, *got, still_open, thread]


rows = [asyncio.run(trial(rule))
        for rule in ("none", *STRATEGIES)]
table(rows, ["rule", "first", "second", "open", "thread"])
