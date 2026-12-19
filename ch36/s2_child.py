"""The refund of S6 in a process of its own, killed at a point.

argv: mode (sync, async, exit or none), point (one of POINTS),
SQLite file, key (1: idempotency key, 0: none), delay of every
saver write in seconds.
"""
import sqlite3
import sys
import time

from langgraph.checkpoint.sqlite import SqliteSaver
from larch import shop

from ch36.refund_flow import S6, build

mode, point, db, key, delay = sys.argv[1:]

class SlowSaver(SqliteSaver):           # a database far away
    def put(self, *args):
        time.sleep(float(delay))
        return super().put(*args)

    def put_writes(self, *args):
        time.sleep(float(delay))
        return super().put_writes(*args)

def hook(reached: str) -> None:         # called at every point
    if reached == point:
        print("at", reached, flush=True)  # the parent kills us
        time.sleep(60)                    # while we wait here

saver = SlowSaver(sqlite3.connect(db, check_same_thread=False))
graph = build(shop.open(fresh=False, seed=36), hook=hook,
              idempotent=key == "1",
              checkpointer=None if mode == "none" else saver)
graph.invoke(S6, {"configurable": {"thread_id": "LL-10423"}},
             durability=None if mode == "none" else mode)
print("finished without reaching", point)
