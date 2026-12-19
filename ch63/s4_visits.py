"""Day 1: a refund that waits for a signature. Day 10: news?"""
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
from langgraph.types import Command

import larch
from larch import clock, shop

from ch60.chain import ChainLog, first_break
from ch63.desk.agent import build
from ch63.desk.policy import decide

MAYA = {"customer": "maya.ortiz@fernmail.example"}
OWEN = {"customer": "owen.pritchard@slatemail.example"}

larch.reset()
s, log = shop.open(), ChainLog()
desk = build(s, store=InMemoryStore(),
             checkpointer=InMemorySaver(), sink=log.add)


def say(thread: str, text: str, who: dict):
    config = {"configurable": {"thread_id": thread}}
    return desk.invoke({"messages": [("user", text)]}, config,
                       context=who, version="v2"), config


out, config = say("day-1", "Please refund the dented stove of"
                  " order LL-10423. My email is"
                  " maya.ortiz@fernmail.example", MAYA)
wish = out.interrupts[0].value["action_requests"][0]
print("waiting:", wish["name"], *wish["args"].values())
lena = {"reviewer": "ST-03"}             # from her own login
out = desk.invoke(Command(resume=decide(out.interrupts[0].value)),
                  config, context=lena, version="v2")
print("day 1 :", out.value["messages"][-1].text[:52])
print("ledger:", [(r["amount"], r["approved_by"])
                  for r in s.ledger("LL-10423")])

clock.advance(9 * 86_400)
for who, name in ((MAYA, "Maya"), (OWEN, "Owen")):
    out, _ = say(f"day-10-{name}", "Where is my order?", who)
    messages = out.value["messages"]
    first = messages[1].usage_metadata["input_tokens"]
    print(f"day 10, {name}, first call {first:,} tokens in:")
    print("  ", messages[-1].text[:58])
print("audit records:", len(log.records),
      "| first break:", first_break(log.records))
