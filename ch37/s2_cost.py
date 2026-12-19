"""What a pause costs on SQLite: bytes on disk, time to resume."""
import random
import statistics
import tempfile
import time

import larch
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from larch.show import table

from ch36.refund_flow import S3, S6, build

SIZES = ("SELECT length(checkpoint) FROM checkpoints"
         " WHERE thread_id = ? ORDER BY checkpoint_id")
PAUSE = ("SELECT sum(length(value)) FROM writes"
         " WHERE thread_id = ? AND channel = '__interrupt__'")
OK = Command(resume={"approved": True, "reviewer": "ST-03"})
marks: dict[str, float] = {}


def cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def mark(point: str) -> None:           # the hook of build()
    marks[point] = time.perf_counter()


random.seed(37)                     # version strings (35.7)
folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
db = f"{folder.name}/cost.sqlite"
with folder, SqliteSaver.from_conn_string(db) as saver:
    graph = build(checkpointer=saver, hook=mark)
    sql = saver.conn.execute            # SQL on the saver's file
    flowing, resumed = [], []
    for i in range(21):                 # run 0 warms up
        larch.reset()                   # fresh shop, tent unpaid
        graph.invoke(S6, cfg(f"S6-{i}"))
        flowing.append(marks["refund:before"] - marks["decide"])
        graph.invoke(S3, cfg(f"S3-{i}"))    # pauses at approve
        start = time.perf_counter()
        graph.invoke(OK, cfg(f"S3-{i}"))    # the answer
        resumed.append(marks["refund:before"] - start)
    six, three = ([n for n, in sql(SIZES, (t,))]
                  for t in ("S6-0", "S3-0"))
    asked = sql(PAUSE, ("S3-0",)).fetchone()[0]
table([["checkpoint after decide", six[3], three[3]],
       ["the question (__interrupt__)", 0, asked],
       ["last checkpoint", six[-1], three[-1]]],
      ["bytes on SQLite", "S6 (no pause)", "S3 (paused)"])
ms = lambda xs: f"{statistics.median(xs[1:]) * 1000:.1f} ms"
print(f"to the refund node: {ms(flowing)} from decide, "
      f"{ms(resumed)} from the answer")
