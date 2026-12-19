"""Two one-node graphs for mistakes 18 and 19 of 53.6."""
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

import time

from langgraph.graph import START, StateGraph
from langgraph.types import interrupt
from typing_extensions import TypedDict


class Job(TypedDict, total=False):
    done: str


def work(state: Job) -> Job:
    time.sleep(3)                   # a slow job: 3 s of real time
    return {"done": "worked"}


def ask(state: Job) -> Job:
    return {"done": interrupt("Refund USD 78.00?")}


def one(name: str, fn):
    b = StateGraph(Job)
    b.add_node(name, fn)
    b.add_edge(START, name)
    return b.compile()


slow = one("work", work)
asks = one("ask", ask)
