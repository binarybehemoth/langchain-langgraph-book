"""The batch module made durable from outside: tasks, a retry
policy and an entrypoint, without editing the module."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.types import RetryPolicy

import larch
from larch import shop

from ch40 import refund_batch            # the module as it was

REQUESTS = [
    {"order_id": "LL-10423", "amount": 54.0, "reason": "igniter"},
    {"order_id": "LL-11689", "amount": 89.0, "reason": "dented"},
    {"order_id": "LL-11689", "amount": 24.0, "reason": "faulty"},
]


def done() -> str:                       # what the shop has seen
    s = shop.default()
    paid = [r for r in s.ledger() if r["created_at"] >= "2026-12-01"]
    return f"refunds {len(paid)}, emails {len(s.outbox())}"


def step(fn, **policies):                # a task that waits for
    durable = task(**policies)(fn)       # its own result
    return lambda *args: durable(*args).result()

retry = RetryPolicy(initial_interval=0.01, jitter=False)
refund_batch.pay = step(refund_batch.pay)
refund_batch.tell = step(refund_batch.tell, retry_policy=retry)
run = entrypoint(checkpointer=InMemorySaver())(refund_batch.run)

larch.reset()
cfg = {"configurable": {"thread_id": "batch:2026-12-01"}}
try:
    for update in run.stream(REQUESTS, cfg):
        if update.get("pay") == "RF-10136":     # 2nd refund done
            shop.default().fail_next(3)     # 3 calls fail
except shop.ServiceError as e:
    print(f"stopped ({e.code}): {done()}")
print("resumed:", run.invoke(None, cfg))
print(done())
