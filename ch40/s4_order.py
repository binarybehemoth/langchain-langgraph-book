"""A value read outside a task changes between pause and resume:
the replayed results land on the wrong orders, without an error."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.types import Command, interrupt

import larch
from larch import shop

INBOX = ["LL-10423", "LL-10877"]     # refund requests, newest first


@task
def refundable(order_id: str) -> float:
    return shop.get_order(order_id)["refundable"]

@entrypoint(checkpointer=InMemorySaver())
def batch(day: str) -> dict:
    queue = list(INBOX)                     # read OUTSIDE a task
    futures = {o: refundable(o) for o in queue}     # all at once
    amounts = {o: f.result() for o, f in futures.items()}
    interrupt({"total": sum(amounts.values())})    # a manager
    return amounts

larch.reset()
cfg = {"configurable": {"thread_id": "batch:2026-12-01"}}
out = batch.invoke("2026-12-01", cfg)
print("asked:", out["__interrupt__"][0].value)
INBOX.insert(0, "LL-11231")                 # a request arrives
print("got:", batch.invoke(Command(resume="ST-01"), cfg))
