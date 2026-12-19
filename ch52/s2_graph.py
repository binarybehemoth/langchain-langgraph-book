"""The path through a graph: the history, and agentevals."""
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

from agentevals.graph_trajectory.strict import (
    graph_trajectory_strict_match)
from agentevals.graph_trajectory.utils import (
    extract_langgraph_trajectory_from_thread)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from larch import shop

from ch36.refund_flow import S3, S6, build

flow = build(shop.open(), checkpointer=InMemorySaver())
s6 = {"configurable": {"thread_id": "s6"}}
flow.invoke(S6, s6)                          # USD 54.00: at once
history = reversed(list(flow.get_state_history(s6)))
print("S6:", [n for snap in history for n in snap.next])
s3 = {"configurable": {"thread_id": "s3"}}
flow.invoke(S3, s3)                          # USD 349.00: a pause
flow.invoke(Command(resume={"approved": True,
                            "reviewer": "ST-03"}), s3)
path = extract_langgraph_trajectory_from_thread(flow, s3)
for run in path["outputs"]["steps"]:          # one list per run
    print("S3:", run)
gold = {"results": [], "steps": [
    ["__start__", "lookup", "decide", "approve", "__interrupt__"],
    ["refund", "notify"]]}
print("S3 as designed:", graph_trajectory_strict_match(
    outputs=path["outputs"], reference_outputs=gold)["score"])
