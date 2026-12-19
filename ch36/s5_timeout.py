"""Node timeouts: a refund that pays, then answers late; and a
long job that stays alive by sending heartbeats."""
import asyncio
import textwrap
import time

from langgraph.errors import NodeTimeoutError
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy, TimeoutPolicy
from larch import shop
from typing_extensions import TypedDict


class Job(TypedDict, total=False):
    beat: bool
    result: str


def run(node, beat: bool = True, **policies) -> str:
    graph = StateGraph(Job).add_node(node, **policies)
    graph = graph.add_edge(START, node.__name__).compile()
    try:
        return asyncio.run(graph.ainvoke({"beat": beat}))["result"]
    except NodeTimeoutError as e:        # cut "(elapsed: ...)"
        return textwrap.fill(str(e).split(" (")[0], 64)


s = shop.open()

def pay_slowly() -> dict:                # runs in a thread
    paid = s.refund_order("LL-10423", 54.0, "dented stove")
    time.sleep(0.3)                      # the answer comes late
    return paid

async def refund(state: Job) -> dict:
    paid = await asyncio.to_thread(pay_slowly)
    return {"result": paid["refund_id"]}

again = RetryPolicy(max_attempts=2, initial_interval=0.01,
                    jitter=False)
print(run(refund, timeout=0.1, retry_policy=again))
time.sleep(0.4)                          # the late calls land
print("ledger:", [r["refund_id"] for r in s.ledger("LL-10423")])

async def sweep(state: Job, runtime: Runtime) -> dict:
    for batch in range(4):               # 0.1 s per batch
        await asyncio.sleep(0.1)
        if state["beat"]:
            runtime.heartbeat()          # "still making progress"
    return {"result": "4 batches done"}

idle = TimeoutPolicy(idle_timeout=0.3, refresh_on="heartbeat")
print(run(sweep, timeout=idle))
print(run(sweep, beat=False, timeout=idle))
