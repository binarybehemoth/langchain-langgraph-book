"""Tracing your own functions with @traceable."""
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

from ch21.support_agent import build_agent
from langsmith import get_current_run_tree, traceable
from langsmith import tracing_context
from larch.models import call, scripted

model = scripted(call("get_order", order_id="LL-12006"),
                 "Your parcel is late.", loop=True)
agent = build_agent(model)
kept = []                             # run trees, to read later


@traceable(run_type="tool",
           process_inputs=lambda i: {"order_id": i["order_id"]})
def lookup(order_id: str, email: str) -> dict:
    if run := get_current_run_tree():          # None when off
        run.metadata["source"] = "orders"
    return {"status": "shipped"}

@traceable(name="answer a customer", tags=["web"])
def answer(text: str) -> str:
    kept.append(get_current_run_tree())
    lookup("LL-12006", "sofia.brandt@mailhaven.example")
    with tracing_context(enabled=False):       # see 50.4
        out = agent.invoke({"messages": [("user", text)]})
    return out["messages"][-1].text

print("off:", answer("Where is LL-12006?"), kept[-1])
with tracing_context(enabled="local"):
    answer("Where is LL-12006?")
for run in [kept[-1], *kept[-1].child_runs]:
    print(f"{run.run_type} {run.name!r} {run.inputs}")
    print("   ", run.tags, run.metadata)
