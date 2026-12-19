"""Mistakes 1-9, 11-17 and 20 of 53.6, each committed once.

One line per mistake: what you see. Rows 10, 18 and 19 need a
listener or the local server: s6_elsewhere.py. About 5 s.
"""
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

import asyncio
import textwrap
import operator
import unittest
from typing import Annotated

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.tools import tool
from langchain_core.language_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt
from langsmith import get_current_run_tree, traceable
from openevals.trajectory import create_trajectory_match_evaluator
from pydantic import BaseModel
from typing_extensions import TypedDict

import larch
from larch import shop
from larch.models import call, scripted
from larch.shop.tools import make_tools

from ch51.judge import grade

T = {"configurable": {"thread_id": "1"}}


class S(TypedDict, total=False):
    x: int
    log: Annotated[list, operator.add]


def graph(*nodes, saver=None, **edges):
    """A chain of nodes from START; edges: extra conditional."""
    b = StateGraph(S)
    for name, fn, *policy in nodes:
        b.add_node(name, fn, retry_policy=policy[0] if policy
                   else None)
    b.add_edge(START, nodes[0][0])
    for (a, _, *_), (z, _, *_) in zip(nodes, nodes[1:]):
        b.add_edge(a, z)
    for source, router in edges.items():
        b.add_conditional_edges(source, router)
    return b.compile(checkpointer=saver)


def m1():                   # a key the state does not declare
    g = graph(("a", lambda s: {"y": 1, "x": 2}))
    out = g.invoke({"x": 0})
    return f"returned y=1 and x=2; state {out}"


def m2():                   # a router names a missing node
    b = StateGraph(S)
    b.add_node("decide", lambda s: {"x": 1})
    b.add_node("refund", lambda s: {"log": ["refunded"]})
    b.add_edge(START, "decide")
    b.add_conditional_edges("decide", lambda s: "refnd")
    with unittest.TestCase().assertLogs("langgraph") as logs:
        out = b.compile().invoke({"x": 0})
    return f"state {out}; {logs.output[0].split(':', 2)[2]}"


def ask_inside_try(s):
    try:
        answer = interrupt("Refund USD 78.00?")
    except Exception as e:          # the mistake
        answer = f"caught {type(e).__name__}"
    return {"log": [answer]}


def m3():
    out = graph(("ask", ask_inside_try), saver=InMemorySaver()
                ).invoke({"x": 0}, T)
    return f"paused: {'__interrupt__' in out}; log {out['log']}"


PAID = []


def pay_then_ask(s):
    PAID.append(78.0)               # the mistake: before the ask
    return {"log": [interrupt("Email the customer too?")]}


def m4():
    g = graph(("pay", pay_then_ask), saver=InMemorySaver())
    g.invoke({"x": 0}, T)
    g.invoke(Command(resume="yes"), T)
    return f"one approval, paid {len(PAID)} times"


LEDGER = []


def pay_reply_lost(s):
    LEDGER.append(78.0)             # the payment goes through,
    if len(LEDGER) == 1:            # the reply does not
        raise ConnectionError("reply lost")
    return {"log": ["paid"]}


def m5():
    retry = RetryPolicy(max_attempts=2, initial_interval=0.01)
    graph(("pay", pay_reply_lost, retry)).invoke({"x": 0})
    return f"one retry, paid {len(LEDGER)} times"


def m6():                   # the whole history again, as dicts
    agent = create_agent(scripted("one", "two"), [],
                         checkpointer=InMemorySaver())
    first = {"role": "user", "content": "a"}
    agent.invoke({"messages": [first]}, T)
    out = agent.invoke({"messages": [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "b"}]}, T)
    return f"{len(out['messages'])} messages after two turns"


def m7():                   # a subgraph shares an appending key
    desk = graph(("price", lambda s: {"log": ["priced"]}))
    out = graph(("intake", lambda s: {"log": ["intake"]}),
                ("desk", desk)).invoke({"x": 0})
    return f"log {out['log']}"


@wrap_model_call
def hide_refund(request, handler):  # hides, does not forbid
    return handler(request.override(tools=[
        t for t in request.tools if t.name != "refund_order"]))


def m8():
    larch.reset()
    s = shop.open()
    agent = create_agent(scripted(
        call("refund_order", order_id="LL-10958", amount=78.0,
             reason="recall"), "Done."),
        make_tools(s, names=("get_order", "refund_order")),
        middleware=[hide_refund])
    agent.invoke({"messages": [("user", "Refund LL-10958.")]})
    rows = len(s.ledger("LL-10958"))
    return f"refund hidden; ledger {rows} row"


def m9():                   # events of a subgraph
    desk = graph(("price", lambda s: {"log": ["priced"]}))
    g = graph(("intake", lambda s: {"x": 1}), ("desk", desk))
    seen = []
    for flag in (False, True):
        parts = g.stream({"x": 0}, stream_mode="updates",
                         subgraphs=flag, version="v2")
        seen.append([n for p in parts for n in p["data"]])
    return f"nodes seen: {seen[0]}, with subgraphs=True {seen[1]}"


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    raise RuntimeError("database is down")


def m11():
    agent = create_agent(scripted(
        call("lookup", order_id="LL-10958"), "Sorry."), [lookup])
    agent.invoke({"messages": [("user", "Where is LL-10958?")]})


def m12():                  # a sync wrapper under ainvoke
    agent = create_agent(scripted("hi"), [],
                         middleware=[hide_refund])
    asyncio.run(agent.ainvoke({"messages": [("user", "x")]}))


def m13():                  # a fake model in an agent with a tool
    agent = create_agent(FakeListChatModel(responses=["hi"]),
                         [lookup])
    agent.invoke({"messages": [("user", "x")]})


class Triage(BaseModel):
    category: str
    urgency: str


def m14():
    model = scripted("That sounds like a defect to me.")
    out = model.with_structured_output(Triage).invoke("Triage it")
    return f"structured output: {out}"


def m15():                  # no step limit of your own
    model = scripted(call("get_order", order_id="LL-10958"),
                     loop=True)      # asks for the tool forever
    agent = create_agent(model, make_tools(names=("get_order",)))
    try:
        agent.invoke({"messages": [("user", "x")]},
                     {"recursion_limit": 60})
    except Exception as e:
        return (f"{type(e).__name__} after {model.calls} model "
                f"calls at limit 60; default limit "
                f"{agent.config['recursion_limit']}")


@traceable
def tag_source(order_id: str) -> str:
    get_current_run_tree().metadata["source"] = "orders"
    return order_id


def m16():                  # fine while tracing is on
    tag_source("LL-10958")          # off: get_current_run_tree()


def m17():                  # the agent improved: one more lookup
    def msgs(*names):
        return [{"role": "user", "content": "Refund LL-10958."},
                *[{"role": "assistant", "content": "",
                   "tool_calls": [{"function": {
                       "name": n, "arguments": "{}"}}]}
                  for n in names],
                {"role": "assistant", "content": "Refunded."}]
    ref = msgs("get_order", "refund_order")
    new = msgs("get_order", "search_handbook", "refund_order")
    out = []
    for mode in ("strict", "superset"):
        judge = create_trajectory_match_evaluator(
            trajectory_match_mode=mode,
            tool_args_match_mode="ignore")
        result = judge(outputs=new, reference_outputs=ref)
        out.append(f"{mode} {result['score']}")
    return ", ".join(out)


FRIENDLY = (" Thank you for shopping with us. We are always happy"
            " to help, so please contact our friendly team if"
            " anything else comes up.")


def m20():                  # the same wrong answer, friendlier
    ask = "How long do I have to return unused boots?"
    ref = ("Items can be returned within 30 days of delivery, "
           "unused and in their original packaging.")
    wrong = "Boots can be returned within 14 days if unused."
    a = grade(ask, wrong, ref)
    b = grade(ask, wrong + FRIENDLY, ref)
    return (f"wrong answer {a.score:.2f} passed={a.passed}; "
            f"friendlier {b.score:.2f} passed={b.passed}")


for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17,
          20):
    try:
        said = globals()[f"m{n}"]()
    except Exception as e:
        text = str(e).splitlines()[0] if str(e) else "(no text)"
        said = f"{type(e).__name__}: {text}"
    print(textwrap.fill(f"{n:2} {said}", 66,
                        subsequent_indent="   "))
