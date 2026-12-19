"""Tags, metadata, a run name and a run id, seen by the tracer."""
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

import hashlib
import uuid

from ch21.support_agent import PROMPT, build_agent
from ch50.tracer import Tracer
from larch.models import call, scripted

model = scripted(call("get_order", order_id="LL-12006"), "Late.")
desk = build_agent(model).with_config(tags=["desk:orders"])
version = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
run_id = uuid.uuid5(uuid.NAMESPACE_URL, "ticket/T-10401")
tracer = Tracer()
desk.invoke(
    {"messages": [("user", "Where is LL-12006?")]},
    {"callbacks": [tracer], "run_name": "S1", "run_id": run_id,
     "tags": ["web"], "configurable": {"thread_id": "t-9"},
     "metadata": {"release": "7",
                  "prompt": f"support@{version}"}})
root = tracer.roots[0]
model_call = root.child_runs[0].child_runs[0]
for run in (root, model_call):
    print(run.name, sorted(run.tags))
    print("   ", *(f"{k}={run.metadata[k]}" for k in
                   ("release", "prompt", "thread_id")))
print("root id is ours:", root.id == run_id)
