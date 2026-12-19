"""The seven failures of Table 36.1, each run for real.

Every function takes (defense, key) and returns the refunds in
the ledger of LL-10423 and the emails in the outbox after the
job is done: defense switches on the protection named in the
table, key the idempotency key of 36.8.3. Without a defense
the operator starts the request again from the input, as in
30.2. Used by s1_failures.py (the table) and s8_keys.py.
"""
import asyncio
import operator
import tempfile
import time
from pathlib import Path
from typing import Annotated

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained
from langgraph.graph import START, StateGraph
from langgraph.runtime import RunControl
from langgraph.types import RetryPolicy
from larch import shop
from larch.shop import ServiceError
from typing_extensions import TypedDict

from ch36.crash import crash_at
from ch36.refund_flow import S6, build, refund_key

CHILD = Path(__file__).with_name("s2_child.py")
CONFIG = {"configurable": {"thread_id": "LL-10423"}}
FAST = RetryPolicy(initial_interval=0.01, jitter=False)


def counts(s) -> tuple[int, int]:
    return len(s.ledger("LL-10423")), len(s.outbox())


def killed(point: str):
    """The process is killed at point (a child, 36.3)."""
    def run(defense: bool, key: bool) -> tuple[int, int]:
        shop.reset_work(seed=36)
        with tempfile.TemporaryDirectory(
                ignore_cleanup_errors=True) as folder:
            db = str(Path(folder) / "threads.sqlite")
            crash_at(CHILD, "sync" if defense else "none",
                     point, db, int(key), 0)
            with shop.open(fresh=False, seed=36) as s:
                if defense:              # resume the thread
                    with SqliteSaver.from_conn_string(db) as cp:
                        build(s, checkpointer=cp,
                              idempotent=key).invoke(None, CONFIG)
                else:                    # run it again
                    build(s, idempotent=key).invoke(S6)
                result = counts(s)
        shop.reset_work(seed=36)
        return result
    return run


class Late(TypedDict, total=False):
    refund_id: str
    log: Annotated[list[str], operator.add]


def late(defense: bool, key: bool) -> tuple[int, int]:
    """The first refund call pays, then answers after 0.3 s."""
    with shop.open() as s:
        slow = [True]

        def pay() -> dict:
            paid = s.refund_order(
                S6["order_id"], 54.0, S6["reason"],
                idempotency_key=refund_key(S6) if key else None)
            if slow:
                slow.clear()
                time.sleep(0.3)          # the answer is late
            return paid

        async def refund(state: Late) -> dict:
            paid = await asyncio.to_thread(pay)
            return {"refund_id": paid["refund_id"]}

        def notify(state: Late) -> dict:
            s.send_email("maya.ortiz@fernmail.example",
                         "Refund for LL-10423", state["refund_id"])
            return {"log": ["notify"]}

        b = StateGraph(Late)
        b.add_node("refund", refund, **(
            {"timeout": 0.1, "retry_policy": FAST} if defense
            else {}))
        b.add_node("notify", notify)
        b.add_edge(START, "refund")
        b.add_edge("refund", "notify")
        asyncio.run(b.compile().ainvoke({}))
        time.sleep(0.4)                  # the late call lands
        return counts(s)


def lost_reply(defense: bool, key: bool) -> tuple[int, int]:
    """The refund service pays, then reports an error."""
    with shop.open() as s:
        armed = [True]

        def hook(point: str) -> None:
            if point == "refund:before" and armed:
                armed.clear()
                s.fail_next(1, after=True)

        graph = build(s, hook=hook, idempotent=key,
                      retry=FAST if defense else None)
        try:
            graph.invoke(S6)
        except ServiceError:             # run it again
            build(s, idempotent=key).invoke(S6)
        return counts(s)


def bug(defense: bool, key: bool) -> tuple[int, int]:
    """notify raises a KeyError until the fix is deployed."""
    with shop.open() as s:
        broken = [True]

        def hook(point: str) -> None:
            if point == "notify:before" and broken:
                raise KeyError("template")

        graph = build(s, hook=hook, idempotent=key,
                      checkpointer=InMemorySaver() if defense
                      else None)
        try:
            graph.invoke(S6, CONFIG)
        except KeyError:
            broken.clear()               # the fix
        graph.invoke(None if defense else S6, CONFIG)
        return counts(s)


def stopped(defense: bool, key: bool) -> tuple[int, int]:
    """A stop request arrives while refund runs."""
    if not defense:                      # the stop kills it
        return killed("refund:after")(False, key)
    with shop.open() as s:
        control = RunControl()

        def hook(point: str) -> None:
            if point == "refund:after":  # the signal handler
                control.request_drain("SIGTERM")

        graph = build(s, hook=hook, idempotent=key,
                      checkpointer=InMemorySaver())
        try:
            graph.invoke(S6, CONFIG, control=control)
        except GraphDrained:
            graph.invoke(None, CONFIG)   # the next process
        return counts(s)


def twice(defense: bool, key: bool) -> tuple[int, int]:
    """The same request arrives twice."""
    with shop.open() as s:
        graph = build(s, idempotent=key,
                      checkpointer=InMemorySaver() if defense
                      else None)
        for _ in range(2):               # one thread per order
            graph.invoke(S6, CONFIG)
        return counts(s)


FAILURES = {
    "dies between steps": killed("notify:before"),
    "dies inside refund": killed("refund:after"),
    "answers too late": late,
    "pays, then errors": lost_reply,
    "a bug in notify": bug,
    "told to stop": stopped,
    "same request twice": twice,
}
