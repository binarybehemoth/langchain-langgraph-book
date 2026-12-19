"""A worker dies after it paid a refund; another one finishes.

Two runs wait in the table: Maya's stove (S6, USD 54.00) and
Jonah's tent (S3, needs a supervisor). Worker 1 runs the refund
workflow of 36.3 with a hook that stands for a killed process
just before the email. Worker 2 then asks for work three times
on the shop's virtual clock: at once, again, and 31 s later.
"""
import sqlite3
import tempfile
from pathlib import Path

import larch
from ch36 import refund_flow
from langgraph.checkpoint.sqlite import SqliteSaver
from larch import clock, shop

from ch55.queue_table import RunQueue, work


class Died(BaseException):
    """Stands for a killed process: no except clause sees it."""


def die_before_mail(point: str) -> None:
    if point == "notify:before":
        raise Died


def report(what: str) -> None:
    print(f"{what:17} {queue.statuses()} refunds "
          f"{len(s.ledger('LL-10423'))}, mails {len(s.outbox())}")


larch.reset()
s = shop.open()                             # a private shop
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    queue = RunQueue(str(Path(d) / "runs.sqlite"))
    saver = SqliteSaver(sqlite3.connect(
        Path(d) / "threads.sqlite", check_same_thread=False))
    queue.put("LL-10423", refund_flow.S6)    # USD 54.00
    queue.put("LL-10877", refund_flow.S3)    # needs approval
    one = refund_flow.build(s, checkpointer=saver,
                            hook=die_before_mail)
    two = refund_flow.build(s, checkpointer=saver)
    try:
        work(queue, one, clock.elapsed())
    except Died:
        report("worker 1 died")
    for wait in (0, 0, 31):                  # the lease is 30 s
        clock.advance(wait)
        report(work(queue, two, clock.elapsed()))
    saver.conn.close()
    queue.close()
s.close()
