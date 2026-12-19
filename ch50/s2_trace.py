"""See one question travel through the agent (scenario S1)."""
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
from ch50.tracer import Tracer
from langchain_core.tracers.context import collect_runs
from larch.models import call, scripted

MAIL = "sofia.brandt@mailhaven.example"
ASK = {"messages": [
    ("user", f"Where is my order LL-12006? {MAIL}")]}
model = scripted(
    call("get_order", order_id="LL-12006"),
    call("track_shipment", order_id="LL-12006"),
    call("create_ticket", email=MAIL, priority="high",
         subject="Late parcel LL-12006",
         body="No scan for 8 days."),
    "Your parcel LL-12006 is late. I opened ticket T-10401.")

larch.reset()
tracer = Tracer()
build_agent(model).invoke(ASK, {"callbacks": [tracer]})
tracer.show()

larch.reset()                         # rewinds the script
with collect_runs() as collector:     # the ready-made collector
    build_agent(model).invoke(ASK)
runs = collector.traced_runs
print(f"collect_runs: {len(runs)} roots,",
      sum(len(r.child_runs) for r in runs), "children")
