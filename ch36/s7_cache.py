"""Caching node results: a lookup worth caching, and a refund
that must never be cached."""
from langgraph.cache.memory import InMemoryCache
from langgraph.graph import START, StateGraph
from langgraph.types import CachePolicy
from larch import shop
from typing_extensions import TypedDict


class Ask(TypedDict, total=False):
    order_id: str
    question: str
    answer: str


s = shop.open()


def lookup(state: Ask) -> dict:
    return {"answer": s.get_order(state["order_id"])["status"]}


def refund(state: Ask) -> dict:
    paid = s.refund_order(state["order_id"], 54.0, "dented")
    return {"answer": paid["refund_id"]}


def cached(node, policy):
    builder = StateGraph(Ask).add_node(node, cache_policy=policy)
    builder.add_edge(START, node.__name__)
    return builder.compile(cache=InMemoryCache())

by_order = CachePolicy(key_func=lambda st: st["order_id"],
                       ttl=120)
graph = cached(lookup, by_order)
for question in ("Is it delivered?", "Where is it?"):
    ask = {"order_id": "LL-10423", "question": question}
    part = list(graph.stream(ask, version="v2"))[-1]["data"]
    print(part["lookup"], part.get("__metadata__"))
print("get_order calls:", len(s.audit()))

graph, maya = cached(refund, by_order), {"order_id": "LL-10423"}
for _ in range(2):                        # the trap
    print(graph.invoke(maya)["answer"], end=" ")
graph.clear_cache()                       # a restart, a TTL
print(graph.invoke(maya)["answer"],
      "| ledger:", len(s.ledger("LL-10423")))
