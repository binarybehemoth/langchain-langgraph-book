"""Keep memories for a while, then forget a customer on request."""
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

import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

import larch
from ch21.support_agent import build_agent

EMAIL = "maya.ortiz@fernmail.example"
ASK = f"Where is my order LL-10423? I am {EMAIL}"
folder = Path(tempfile.mkdtemp())             # removed at the end
db = sqlite3.connect(folder / "shop.db", check_same_thread=False,
                     isolation_level=None)    # see the Pitfall
saver = SqliteSaver(db)
larch.reset()
agent = build_agent(checkpointer=saver)
for thread in ("maya-1", "maya-2"):           # two conversations
    agent.invoke({"messages": [("user", ASK)]},
                 {"configurable": {"thread_id": thread}})


def holding(table: str) -> int:        # rows that hold the address
    return sum(EMAIL.encode() in repr(row).encode() or any(
        isinstance(cell, bytes) and EMAIL.encode() in cell
        for cell in row) for row in db.execute(
            f"SELECT * FROM {table}"))


store = SqliteStore(db, ttl={"default_ttl": 60 * 24 * 365,
                             "refresh_on_read": False})
store.setup()
maya = ("customers", "1")
store.put(maya, "profile", {"email": EMAIL, "boot_size": 42})
store.put(maya, "last_chat", {"topic": "refund"}, ttl=0.01)
print("stored :", [item.key for item in store.search(maya)])
time.sleep(2)                    # 0.01 minutes = 0.6 s, and more
print("swept  :", store.sweep_ttl(), "item")
print("left   :", [item.key for item in store.search(maya)])


def forget(customer: tuple, threads: list[str]) -> int:
    """Erase a customer's memories and conversations."""
    gone = 0
    while items := store.search(customer, limit=100):
        for item in items:
            store.delete(item.namespace, item.key)
            gone += 1
    for thread in threads:
        saver.delete_thread(thread)
        gone += 1
    return gone


tables = ("checkpoints", "writes", "store")
print("before :", {t: holding(t) for t in tables})
print("erased :", forget(maya, ["maya-1", "maya-2"]), "things")
print("after  :", {t: holding(t) for t in tables})
db.close()
shutil.rmtree(folder)
