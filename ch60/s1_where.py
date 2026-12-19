"""One refund for Maya. Where is her email address afterwards?"""
import os
import re

# First lines of every file of this chapter: no trace and no key
# can leave this machine, whatever the shell holds (50.3.1).
for name in list(os.environ):
    if re.search(r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|^OTEL_"
                 r"|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

import larch
from ch21.support_agent import build_agent
from ch22.middleware import AuditLog
from ch50.tracer import Tracer
from larch import shop

EMAIL = "maya.ortiz@fernmail.example"
ASK = ("Please refund the dented stove of order LL-10423."
       f" My email is {EMAIL}")

larch.reset()
s = shop.open()
db = sqlite3.connect(":memory:", check_same_thread=False)
audit, tracer = AuditLog(), Tracer()
agent = build_agent(shop=s, middleware=[audit],
                    checkpointer=SqliteSaver(db))
config = {"configurable": {"thread_id": "maya-1"},
          "callbacks": [tracer]}
agent.invoke({"messages": [("user", ASK)]}, config)


def rows(table: str) -> str:
    found = total = 0
    for row in db.execute(f"SELECT * FROM {table}"):
        total += 1
        found += any(EMAIL.encode() in cell for cell in row
                     if isinstance(cell, bytes))
    return f"{found} of {total} rows"


def runs(run) -> tuple[int, int]:
    here = EMAIL in str(run.inputs) + str(run.outputs)
    below = [runs(child) for child in run.child_runs]
    return (here + sum(h for h, _ in below),
            1 + sum(n for _, n in below))


print("checkpoints:", rows("checkpoints"))
print("writes     :", rows("writes"))
print("trace      : {} of {} runs".format(*runs(tracer.roots[0])))
print("audit log  :", sum(EMAIL in str(e) for e in audit.events),
      "of", len(audit.events), "events")
print("outbox     :", sum(EMAIL in str(m) for m in s.outbox()),
      "of", len(s.outbox()), "mails")
