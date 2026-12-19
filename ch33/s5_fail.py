"""One worker fails: what the thread keeps, what runs again."""
from langgraph.checkpoint.memory import InMemorySaver

from ch33.s5_send import TICKETS, Job, build, label

ran, down = [], {"T-10008"}              # one call fails, once

def flaky(job: Job) -> dict:
    if job["ticket"]["id"] in down:
        down.clear()
        raise ConnectionError("carrier API down")
    ran.append(job["ticket"]["id"])
    return label(job)                    # the worker of 33.5

graph = build(flaky, InMemorySaver())
config = {"configurable": {"thread_id": "batch-1"}}
try:
    graph.invoke({"tickets": TICKETS[:4]}, config)
except ConnectionError as e:
    saved = graph.get_state(config)
    print(f"{e} | finished: {len(ran)} | next: {saved.next}")
ran.clear()
out = graph.invoke(None, config)         # resume the thread
print("ran on resume:", ran, "|", out["report"])
