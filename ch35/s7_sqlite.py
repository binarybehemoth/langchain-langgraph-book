"""What SqliteSaver writes to disk, and how a thread grows."""
import random
import sqlite3

import larch
from langgraph.checkpoint.sqlite import SqliteSaver
from larch import shop

from ch35.flow import build

DB = shop.cache_dir() / "ch35-threads.sqlite"   # a cache folder
DB.unlink(missing_ok=True)
SIZE = ("SELECT count(*), sum(length(checkpoint)), "
        "max(length(checkpoint)) FROM checkpoints")
larch.reset()
random.seed(35)                         # see the text
jonah = {"configurable": {"thread_id": "LL-10877"}}   # no refund
with SqliteSaver.from_conn_string(str(DB)) as saver:
    graph = build(saver)
    for run in range(1, 31):            # 30 runs on one thread
        graph.invoke({"order_id": "LL-10877"}, jonah)
        if run in (1, 10, 30):
            rows, size, top = saver.conn.execute(SIZE).fetchone()
            print(f"run {run:2}: {rows:3} checkpoints, "
                  f"{size:7,} bytes, newest row {top:5,}")

con = sqlite3.connect(DB)
print(con.execute("SELECT type, metadata FROM checkpoints "
                  "ORDER BY checkpoint_id DESC").fetchone())
con.close()
for f in DB.parent.glob(DB.name + "*"):   # also -wal and -shm
    f.unlink()
