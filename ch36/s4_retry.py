"""RetryPolicy on the carrier lookup: default waits on the virtual
clock, then a retry rule of your own."""
import random
import time
from types import SimpleNamespace

import langgraph.pregel._retry as engine
import larch
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy
from larch import clock, shop
from larch.shop import ServiceError
from typing_extensions import TypedDict

tries: list[int] = []


class Order(TypedDict, total=False):
    order_id: str
    status: str


def refund(state: Order, runtime: Runtime) -> dict:
    tries.append(runtime.execution_info.node_attempt)
    shop.refund_order(state["order_id"], 349.0, "pole")  # > 100
    return {"status": "refunded"}


def one_node(node, policy):
    builder = StateGraph(Order).add_node(node, retry_policy=policy)
    return builder.add_edge(START, node.__name__).compile()


# Show the waits without waiting: the engine sleeps on larch's
# virtual clock (a trick for this listing, never for production)
engine.time = SimpleNamespace(sleep=clock.sleep, time=time.time)
random.seed(36)                         # jitter is random

def track(state: Order, runtime: Runtime) -> dict:
    n = runtime.execution_info.node_attempt
    print(f"  attempt {n} at {clock.elapsed():4.2f} s")
    found = shop.track_shipment(state["order_id"])
    return {"status": found["status"]}

larch.reset()
shop.default().fail_next(2)             # carrier down twice
print("default policy:", one_node(track, RetryPolicy())
      .invoke({"order_id": "LL-12006"})["status"])


def transient(error: Exception) -> bool:  # the shop says which
    return isinstance(error, ServiceError) and error.retryable


for rule in (RetryPolicy(), RetryPolicy(retry_on=transient)):
    tries.clear()
    try:                                # the tent of LL-10877
        one_node(refund, rule).invoke({"order_id": "LL-10877"})
    except ServiceError as e:
        print(f"{rule.retry_on.__name__}: {e.code},"
              f" {len(tries)} attempt(s)")
