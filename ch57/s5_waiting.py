"""Two approvals wait. Which new version loses them?"""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import sqlite3

from langchain.agents.middleware import (HumanInTheLoopMiddleware,
                                         ModelCallLimitMiddleware)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import larch
from ch21.support_agent import build_agent
from ch57.preflight import in_use, stranded
from larch import shop

RULE = {"refund_order": {"allowed_decisions": ["approve",
                                               "reject"]}}
ASK = ("Please refund the dented stove of order LL-10423."
       " My email is maya.ortiz@fernmail.example")
YES = Command(resume={"decisions": [{"type": "approve"}]})


def version(*middleware):
    return build_agent(shop=s, middleware=list(middleware),
                       checkpointer=saver)


larch.reset()
s = shop.open()
saver = SqliteSaver(sqlite3.connect(":memory:",
                                    check_same_thread=False))
v1 = version(HumanInTheLoopMiddleware(interrupt_on=RULE))
for thread in ("maya-1", "maya-2"):
    config = {"configurable": {"thread_id": thread}}
    v1.invoke({"messages": [("user", ASK)]}, config)


class ShopApproval(HumanInTheLoopMiddleware):
    """Our own class: one more check will go in here."""


waiting = in_use(v1, saver)
print("waiting: ", dict(waiting))
v2 = version(ModelCallLimitMiddleware(run_limit=8),
             HumanInTheLoopMiddleware(interrupt_on=RULE))
v3 = version(ShopApproval(interrupt_on=RULE))
print("v2 loses:", stranded(waiting, v2))
print("v3 loses:", stranded(waiting, v3))
for name, graph in (("v3", v3), ("v2", v2)):
    nxt = graph.get_state(config).next
    out = graph.invoke(YES, config)
    print(f"{name}: next {nxt}")
    print(f"    refunds {len(s.ledger('LL-10423'))}, last message"
          f" {out['messages'][-1].text[:28]!r}")
