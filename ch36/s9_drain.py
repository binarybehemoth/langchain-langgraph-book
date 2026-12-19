"""Stop a running refund with a signal: drained after the step,
or ended at once. The file is the parent and, with arguments,
the child (run here on Windows)."""
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained
from langgraph.runtime import RunControl
from larch import shop

from ch36.refund_flow import S6, build

CONFIG = {"configurable": {"thread_id": "LL-10423"}}
WINDOWS = os.name == "nt"
STOP = signal.SIGBREAK if WINDOWS else signal.SIGTERM


def hook(point: str) -> None:
    if point == "refund:after":          # paid, still busy
        print("at", point, flush=True)
        time.sleep(0.5)


def serve(db: str, drain: bool) -> None:  # the child process
    control = RunControl()
    if drain:                            # stop after this step
        signal.signal(STOP, lambda n, _: control.request_drain(
            signal.Signals(n).name))
    graph = build(shop.open(fresh=False, seed=36), hook=hook,
                  checkpointer=SqliteSaver(sqlite3.connect(
                      db, check_same_thread=False)),
                  idempotent=False)
    try:
        graph.invoke(S6, CONFIG, control=control)
    except GraphDrained as e:
        print(f"drained ({e.reason}),"
              f" next {graph.get_state(CONFIG).next}")


def stop(db: str, drain: bool) -> str:   # the parent
    child = subprocess.Popen(
        [sys.executable, __file__, db, str(int(drain))],
        stdout=subprocess.PIPE, text=True, creationflags=(
            subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS
            else 0))
    child.stdout.readline()              # "at refund:after"
    child.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS
                      else signal.SIGTERM)
    said, _ = child.communicate(timeout=60)
    return said.strip() or f"ended, exit code {child.returncode:#x}"


if len(sys.argv) == 3:
    serve(sys.argv[1], sys.argv[2] == "1")
    sys.exit()
for drain in (True, False):
    shop.reset_work(seed=36)
    with tempfile.TemporaryDirectory(
            ignore_cleanup_errors=True) as folder:
        db = str(Path(folder) / "threads.sqlite")
        print("handler:" if drain else "none:", stop(db, drain))
        with shop.open(fresh=False, seed=36) as s, \
                SqliteSaver.from_conn_string(db) as saver:
            graph = build(s, checkpointer=saver, idempotent=False)
            graph.invoke(None, CONFIG)   # the next process
            print(f"  resumed: {len(s.ledger('LL-10423'))}"
                  f" refund(s), {len(s.outbox())} email(s)")
shop.reset_work(seed=36)
