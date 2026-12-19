"""Tests of draw.steps and draw.lanes."""

from __future__ import annotations

import operator
import re
from typing import Annotated, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from larch import draw


class S(TypedDict):
    n: Annotated[list, operator.add]


def _history():
    b = StateGraph(S)
    for name in ("load", "price", "stock", "reply"):
        b.add_node(name, lambda s, name=name: {"n": [name]})
    b.add_edge(START, "load")
    b.add_edge("load", "price")
    b.add_edge("load", "stock")
    b.add_edge(["price", "stock"], "reply")
    b.add_edge("reply", END)
    g = b.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "1"}}
    g.invoke({"n": []}, cfg)
    return list(g.get_state_history(cfg))


def _fonts_ok(svg):
    width = float(re.search(r'viewBox="0 0 ([\d.]+)', svg)[1])
    sizes = [float(x) for x in
             re.findall(r'font-size="([\d.]+)"', svg)]
    assert sizes and min(sizes) >= 0.026 * width


def test_steps_from_a_history():
    svg = draw.steps(_history(), highlight=["reply"])
    _fonts_ok(svg)
    for word in ("load", "price", "stock", "reply", "step 1",
                 "step 3"):
        assert word in svg
    assert "step 4" not in svg and "START" not in svg
    # two barriers between three steps
    assert svg.count("stroke-dasharray") == 2
    assert svg == draw.steps(_history(), highlight=["reply"])


def test_steps_from_a_list_with_copies():
    svg = draw.steps([(1, ["plan"]), (2, ["work"] * 3),
                      (3, ["merge"])])
    assert ">x3<" in svg and svg.count(">work<") == 1
    with pytest.raises(ValueError):
        draw.steps([])


def test_lanes():
    ev = [("process", "lookup"),
          ("process", "refund", "shop"),
          ("shop", "USD 54.00 paid"),
          ("process", "lookup again")]
    names = ["process", "shop"]
    svg = draw.lanes(ev, names, kill=3)
    _fonts_ok(svg)
    assert "killed" in svg and "54.00" in svg
    assert "killed" not in draw.lanes(ev, names)
    with pytest.raises(ValueError):
        draw.lanes([("bank", "x")], names)
    with pytest.raises(ValueError):
        draw.lanes([], names)
