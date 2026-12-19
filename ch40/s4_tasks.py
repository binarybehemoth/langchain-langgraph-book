"""Tasks started together run side by side; a task carries its own
retry and cache policies."""
import time

from langgraph.cache.memory import InMemoryCache
from langgraph.func import entrypoint, task
from langgraph.types import CachePolicy, RetryPolicy

import larch
from larch import shop

ORDERS = ["LL-12006", "LL-11377", "LL-11829", "LL-10423", "LL-10877"]


@task(retry_policy=RetryPolicy(initial_interval=0.01, jitter=False))
def track(order_id: str) -> str:
    time.sleep(0.2)                         # a slow carrier API
    return shop.track_shipment(order_id)["status"]

@task(cache_policy=CachePolicy(ttl=600))    # ten minutes
def in_stock(sku: str) -> int:
    return shop.check_stock(sku)["quantity"]

@entrypoint(cache=InMemoryCache())          # where results are kept
def morning(order_ids: list[str]) -> dict:
    futures = [track(o) for o in order_ids]     # all start at once
    statuses = [f.result() for f in futures]    # then we wait
    return {"statuses": statuses,
            "tents": in_stock("TNT-2041").result()}

larch.reset()
shop.default().fail_next(2)                 # two calls fail
start = time.perf_counter()
out = morning.invoke(ORDERS)
print(*out["statuses"])
print(f"{time.perf_counter() - start:.1f} s for five calls of 0.2 s,",
      out["tents"], "tents in stock")
morning.invoke(ORDERS)                      # the same, again
for service in "track_shipment", "check_stock":
    rows = [a for a in shop.default().audit()
            if a["service"] == service]
    failed = sum(not a["ok"] for a in rows)
    print(f"{service:14} calls {len(rows):2}, failed {failed}")
