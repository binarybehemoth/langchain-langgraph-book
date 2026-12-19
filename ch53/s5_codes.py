"""Five errors raised for real: class and code."""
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

from langchain_core.exceptions import ModelRateLimitError
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

from larch import wire
from larch.models import scripted
from larch.wire import Fault


class S(TypedDict):
    x: int


def graph(*edges, **compile_kw):
    """Nodes a and b each write x; edges as (from, to) pairs."""
    b = StateGraph(S)
    for node in "ab":
        b.add_node(node, lambda s: {"x": s["x"] + 1})
    for edge in edges:
        b.add_edge(*edge)
    return b.compile(**compile_kw)


def endless():                      # a -> a, never ends
    graph((START, "a"), ("a", "a")).invoke(
        {"x": 0}, {"recursion_limit": 5})


def two_writers():                  # a and b write x at once
    graph((START, "a"), (START, "b")).invoke({"x": 0})


def literal_braces():               # JSON in a template
    ChatPromptTemplate.from_messages(
        [("system", 'Reply as {"order_id": ...}.')]).invoke({})


def no_thread():                    # a saver, but no thread_id
    graph((START, "a"), checkpointer=InMemorySaver()).invoke(
        {"x": 0})


def too_fast():                     # the provider answers 429
    with wire.serve(scripted("ok"), port=21530,
                    faults=[Fault(1, status=429)]) as srv:
        model = ChatOpenAI(model="larch-sim-1", api_key="larch",
                           base_url=srv.base_url, max_retries=0)
        model.invoke("hi")


for case in (endless, two_writers, literal_braces, no_thread,
             too_fast):
    try:
        case()
    except ModelRateLimitError as e:    # 429, from any provider
        print(f"{type(e).__name__}: wait, then retry")
    except Exception as e:              # the code ends the text
        code = re.search(r"/errors/([A-Z_]+)", str(e))
        print(type(e).__name__ + ":", code[1] if code else "none")
