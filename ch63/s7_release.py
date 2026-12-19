"""Before a release: can the waiting refunds resume on it?"""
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

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

import larch
from larch import shop

from ch57.preflight import in_use, stranded
from ch63.desk.agent import build

MAYA = {"customer": "maya.ortiz@fernmail.example"}
ASK = ("Please refund the dented stove of order LL-10423."
       " My email is maya.ortiz@fernmail.example")

larch.reset()
saver = InMemorySaver()
old = build(shop.open(), checkpointer=saver)       # released
for thread in ("a", "b"):
    old.invoke({"messages": [("user", ASK)]},
               {"configurable": {"thread_id": thread}},
               context=MAYA)
waiting = in_use(old, saver)
new = build(shop.open(), checkpointer=saver,
            store=InMemoryStore())                 # remembers
print("waiting:", dict(waiting))
print("stranded by the new build:", stranded(waiting, new))
