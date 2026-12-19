"""Kill the refund in each durability mode, look at what the
file holds, then continue the thread in this process."""
import tempfile
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import EmptyInputError
from larch import shop

from ch36.crash import crash_at
from ch36.refund_flow import S6, build

CHILD = Path(__file__).with_name("s2_child.py")
CONFIG = {"configurable": {"thread_id": "LL-10423"}}
TRIALS = [("sync", "notify:before"), ("async", "notify:before"),
          ("exit", "notify:before"), ("sync", "refund:after")]

def crash(mode: str, point: str, folder: str) -> str:
    shop.reset_work(seed=36)               # a fresh shop world
    db = str(Path(folder) / f"{mode}-{point[:6]}.sqlite")
    crash_at(CHILD, mode, point, db, 0, 0.5)
    with SqliteSaver.from_conn_string(db) as saver:
        saved = list(saver.list(CONFIG))   # newest first
    steps = [t.metadata["step"] for t in saved][::-1]
    paid = any(channel == "refund_id" for t in saved
               for _, channel, _ in t.pending_writes)
    print(f"{mode:5} checkpoints {steps}, refund saved: {paid}")
    return db

def resume(db: str) -> str:
    ran = []                               # the hook's points
    with shop.open(fresh=False, seed=36) as s, \
            SqliteSaver.from_conn_string(db) as saver:
        graph = build(s, checkpointer=saver, idempotent=False,
                      hook=ran.append)
        waiting = graph.get_state(CONFIG).next
        try:
            graph.invoke(None, CONFIG)     # continue the thread
        except EmptyInputError:            # nothing was saved
            graph.invoke(S6, CONFIG)       # so start it again
        nodes = [p.split(":")[0] for p in ran if "after" not in p]
        return (f"next {waiting}, ran {', '.join(nodes)}:"
                f" {len(s.ledger('LL-10423'))} refund(s)")

with tempfile.TemporaryDirectory(
        ignore_cleanup_errors=True) as folder:
    report = []
    for mode, point in TRIALS:
        db = crash(mode, point, folder)
        report.append(f"{mode:5} {resume(db)}")
    print(*report, sep="\n")
shop.reset_work(seed=36)                   # leave nothing behind
