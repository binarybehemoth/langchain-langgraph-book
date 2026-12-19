"""Who did what, and has anybody edited the record since?"""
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

import larch
from ch21.support_agent import build_agent
from ch22.middleware import AuditLog
from ch60.chain import ChainLog, first_break
from larch import shop

ASK = ("Please refund the dented stove of order LL-10423."
       " My email is maya.ortiz@fernmail.example")

larch.reset()
log = ChainLog()
session = {"user": "maya", "thread": "maya-1"}   # from the login
audit = AuditLog(lambda event: log.add({**session, **event}))
agent = build_agent(shop=shop.open(), middleware=[audit])
agent.invoke({"messages": [("user", ASK)]})
for number, record in enumerate(log.records):
    event = record["event"]
    print(number, record["at"][11:], record["hash"][:12],
          event["kind"], event.get("tool") or event["model"])
print("as written :", first_break(log.records))

log.records[3]["event"]["args"]["amount"] = 5.40   # an edit
print("amount set :", first_break(log.records))
log.records[3]["event"]["args"]["amount"] = 54.0   # put back
del log.records[-2:]                               # a cut
print("end cut off:", first_break(log.records))
