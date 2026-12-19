"""Approve or reject: two waiting threads, a new graph answers."""
import tempfile

import larch
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from larch import shop

from ch36.refund_flow import S3, build


def cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


ANSWERS = {"jonah-1": {"approved": True, "reviewer": "ST-03"},
           "jonah-2": {"approved": False, "reviewer": "ST-01",
                       "note": "pole bent by misuse, see photo"}}
larch.reset()
folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
db = f"{folder.name}/approvals.sqlite"
with folder:
    with SqliteSaver.from_conn_string(db) as saver:   # requests
        for t in ANSWERS:
            build(checkpointer=saver).invoke(S3, cfg(t))
    with SqliteSaver.from_conn_string(db) as saver:   # days later
        graph = build(checkpointer=saver)             # new graph
        for t, answer in ANSWERS.items():
            waits = graph.get_state(cfg(t)).next
            out = graph.invoke(Command(resume=answer), cfg(t))
            print(t, waits, "->", out["decision"],
                  out.get("approved_by"), out["log"][-1])
paid = shop.default().ledger("LL-10877")
print("ledger:", [(r["amount"], r["approved_by"]) for r in paid],
      "| emails:", len(shop.default().outbox()))
