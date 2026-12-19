"""Tests of larch.show: everything printed fits 66 columns."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import HumanInTheLoopMiddleware
from pydantic import BaseModel

import larch
from larch.models import call, scripted, think
from larch.show import (
    fmt_call,
    rule,
    show,
    show_lines,
    show_stream,
    table,
    table_lines,
)


@tool
def get_order(order_id: str) -> dict:
    """Look up an order by its id."""
    return {"order_id": order_id, "status": "delivered",
            "notes": "left at the front door " * 10}


def lines_of(capsys) -> list[str]:
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert all(len(ln) <= 66 for ln in lines), out
    return lines


def conversation():
    larch.reset()
    model = scripted(
        call("get_order", order_id="LL-10423"),
        "Order LL-10423 was delivered on November 22 and left at "
        "the front door, as the courier's note says. Is there "
        "anything else I can help you with today?")
    agent = create_agent(model, [get_order],
                         system_prompt="Be brief.")
    return agent, agent.invoke(
        {"messages": [("user", "Where is LL-10423?")]})


def test_show_a_conversation(capsys):
    _, state = conversation()
    show(state)
    lines = lines_of(capsys)
    assert lines[0] == "human  Where is LL-10423?"
    assert lines[1] == "ai     get_order(order_id='LL-10423')"
    assert lines[2].startswith("tool   get_order: {")
    assert lines[3].endswith(" ...")       # truncated result
    assert lines[4].startswith("ai     Order LL-10423 was")
    assert lines[5].startswith("       ")  # wrapped, indented


def test_show_usage_roles_and_reasoning(capsys):
    msgs = [SystemMessage("Be brief."), HumanMessage("Hi"),
            scripted(think("Greet back.", "Hello!")).invoke("Hi"),
            ToolMessage("boom", tool_call_id="1", name="t",
                        status="error")]
    show(msgs, usage=True)
    lines = lines_of(capsys)
    assert lines[0] == "system Be brief."
    assert lines[2] == "ai     (thinking) Greet back."
    assert lines[3] == "       Hello!"
    assert lines[4].startswith("       [tokens: in ")
    assert lines[5] == "tool   t (error): boom"


class Answer(BaseModel):
    order_id: str


def test_show_state_extras_and_v2_output(capsys):
    show({"messages": [HumanMessage("x")],
          "structured_response": Answer(order_id="LL-1")})
    lines = lines_of(capsys)
    assert lines[1].startswith("structured_response: ")
    model = scripted(call("get_order", order_id="LL-1"))
    agent = create_agent(model, [get_order],
                         checkpointer=InMemorySaver(),
                         middleware=[HumanInTheLoopMiddleware(
                             interrupt_on={"get_order": True})])
    out = agent.invoke({"messages": [("user", "x")]},
                       {"configurable": {"thread_id": "1"}},
                       version="v2")
    show(out)
    lines = lines_of(capsys)
    assert any(ln.startswith("interrupt: ") for ln in lines)
    show("a plain value " * 12)
    assert len(lines_of(capsys)) == 3


def test_show_stream_v2_parts(capsys):
    agent, _ = conversation()
    larch.reset()
    show_stream(agent.stream(
        {"messages": [("user", "Where is LL-10423?")]},
        stream_mode=["updates", "messages"], version="v2"))
    lines = lines_of(capsys)
    text = "\n".join(lines)
    assert "model  get_order(order_id='LL-10423')" in text
    assert "model:" in text and "tools:" in text
    assert "model  Order LL-10423 was delivered" in text
    larch.reset()  # rewind the scripted model
    show_stream(agent.stream(
        {"messages": [("user", "Where is LL-10423?")]},
        stream_mode=["updates", "messages"], version="v2"),
        mode="updates")
    lines = lines_of(capsys)
    assert lines[0] == "model:"


def test_show_stream_of_a_model(capsys):
    model = scripted("word " * 40)
    show_stream(model.stream("go"))
    lines = lines_of(capsys)
    assert lines[0].startswith("ai     word word")
    assert len(lines) == 4


def test_rule_and_fmt_call(capsys):
    rule("Results")
    rule()
    lines = lines_of(capsys)
    assert lines[0].startswith("-- Results --")
    assert len(lines[0]) == 66 and lines[1] == "-" * 66
    assert fmt_call(call("f", a=1, b="x")) == "f(a=1, b='x')"


def test_table_fits_and_aligns(capsys):
    rows = [{"model": "larch-sim-1", "calls": 3, "usd": 0.5},
            {"model": "x" * 80, "calls": 12, "usd": 12.25}]
    table(rows)
    lines = lines_of(capsys)
    assert lines[0].split() == ["model", "calls", "usd"]
    assert set(lines[1]) <= {"-", " "}
    assert lines[2].endswith(" 3   0.50")
    assert ".." in lines[3]
    table([["a", 1], ["b", None]], ["name", "n"])
    lines = lines_of(capsys)
    assert lines[2] == "a        1"
    assert table_lines([[1.23456]], floatfmt=".3f") == ["1.235"]


def test_show_lines_is_what_show_prints(capsys):
    msgs = [HumanMessage("hello"), AIMessage("hi there")]
    show(msgs)
    assert capsys.readouterr().out.splitlines() == \
        show_lines(msgs)
