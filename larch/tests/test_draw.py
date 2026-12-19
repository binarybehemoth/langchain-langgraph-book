"""Tests of larch.draw: real graphs in, legible SVG out."""

from __future__ import annotations

import operator
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Annotated, TypedDict

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    before_model,
)
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from larch import draw
from larch.draw.canvas import text_width, wrap, wrap_words
from larch.models import call, get_model, scripted
from larch.shop.tools import SUPPORT

NS = "{http://www.w3.org/2000/svg}"
PALETTE = {"#000", "#333", "#666", "#999", "#ccc", "#eee", "#fff",
           "#1f6f8b", "none"}


class S(TypedDict):
    n: int
    log: Annotated[list, operator.add]


def step(state: S) -> dict:
    return {"n": state.get("n", 0) + 1}


@tool
def get_order(order_id: str) -> dict:
    """Look up an order by its id."""
    return {"order_id": order_id, "status": "delivered"}


@tool
def refund_order(order_id: str, amount: float) -> dict:
    """Refund part or all of an order."""
    return {"order_id": order_id, "refunded": amount}


@before_model
def trim_history(state, runtime):
    return None


def graph_of(edges, cond=None, nodes=None):
    g = StateGraph(S)
    names = nodes or sorted({x for e in edges for x in e}
                            - {START, END})
    for name in names:
        g.add_node(name, step)
    for a, b in edges:
        g.add_edge(a, b)
    for src, mapping in (cond or {}).items():
        g.add_conditional_edges(src, lambda s: END, mapping)
    return g.compile()


def graphs():
    """The kinds of graph the book draws."""
    sub = graph_of([(START, "retrieve"), ("retrieve", "rerank"),
                    ("rerank", END)])
    parent = StateGraph(S)
    parent.add_node("intake", step)
    parent.add_node("research", sub)
    parent.add_node("reply", step)
    parent.add_edge(START, "intake")
    parent.add_edge("intake", "research")
    parent.add_edge("research", "reply")
    parent.add_edge("reply", END)
    names = ["route_request", "lookup_customer_profile",
             "search_handbook_documents", "rerank_passages",
             "draft_answer", "grade_answer_quality",
             "rewrite_question", "check_refund_policy",
             "request_supervisor_approval",
             "send_confirmation_email", "create_support_ticket",
             "finalize"]
    big = graph_of(
        [(START, "route_request"),
         ("search_handbook_documents", "rerank_passages"),
         ("rerank_passages", "draft_answer"),
         ("draft_answer", "grade_answer_quality"),
         ("rewrite_question", "search_handbook_documents"),
         ("request_supervisor_approval",
          "send_confirmation_email"),
         ("lookup_customer_profile", "create_support_ticket"),
         ("create_support_ticket", "finalize"),
         ("send_confirmation_email", "finalize"),
         ("finalize", END)],
        cond={"route_request": {
            "account": "lookup_customer_profile",
            "policy": "search_handbook_documents",
            "refund": "check_refund_policy"},
            "grade_answer_quality": {
                "good": "finalize", "bad": "rewrite_question"},
            "check_refund_policy": {
                "small": "send_confirmation_email",
                "large": "request_supervisor_approval"}},
        nodes=names)
    middleware = [trim_history, ModelCallLimitMiddleware(
        run_limit=3), HumanInTheLoopMiddleware(
        interrupt_on={"get_order": True})]
    return {
        "agent": create_agent(scripted("x"), [get_order]),
        "agent_mw": create_agent(scripted("x"), [get_order],
                                 middleware=middleware),
        "branch": graph_of(
            [(START, "classify"), ("refund", END),
             ("answer", END)],
            cond={"classify": {"refund": "refund",
                               "question": "answer"}}),
        "loop": graph_of(
            [(START, "draft"), ("draft", "check")],
            cond={"check": {"retry": "draft", "done": END}}),
        "fan": graph_of(
            [(START, "plan"), ("plan", "w1"), ("plan", "w2"),
             ("plan", "w3"), ("w1", "merge"), ("w2", "merge"),
             ("w3", "merge"), ("merge", END)]),
        "subgraph": parent.compile(),
        "big": big,
    }


GRAPHS = graphs()


def parse(text):
    """Root element, viewBox width and height."""
    root = ET.fromstring(text)
    assert root.tag == NS + "svg"
    _, _, w, h = (float(v) for v in root.get("viewBox").split())
    return root, w, h


def check_house_style(text):
    """Assertions every figure must pass; returns the root."""
    root, w, h = parse(text)
    assert text.isascii()
    assert "href" not in text and "url(" not in text
    font = root.get("font-family")
    assert font == "Arial, Helvetica, sans-serif"
    sizes = [float(e.get("font-size")) for e in root.iter()
             if e.get("font-size")]
    assert sizes and min(sizes) >= 0.026 * w
    for e in root.iter():
        for key in ("fill", "stroke"):
            if e.get(key):
                assert e.get(key) in PALETTE, (key, e.get(key))
    for e in root.iter(NS + "text"):
        size = float(e.get("font-size"))
        bold = e.get("font-weight") == "bold"
        tw = text_width(e.text or "", size, bold)
        x, y = float(e.get("x")), float(e.get("y"))
        left = {"start": x, "middle": x - tw / 2,
                "end": x - tw}[e.get("text-anchor", "start")]
        assert left >= 0 and left + tw <= w, e.text
        assert y - size >= 0 and y + size * 0.3 <= h, e.text
    return root


def node_boxes(root):
    """Solid outlined rects: graph nodes, never overlapping."""
    out = []
    for e in root.iter(NS + "rect"):
        if (e.get("stroke") and not e.get("stroke-dasharray")
                and e.get("x") is not None):
            out.append(tuple(float(e.get(k)) for k in (
                "x", "y", "width", "height")))
    return out


def overlaps(a, b):
    return (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
            and a[1] < b[1] + b[3] and b[1] < a[1] + a[3])


def texts(root):
    return [e.text for e in root.iter(NS + "text")]


# --- graphs -----------------------------------------------------


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_graph_figures_pass_the_house_style(name):
    for xray in (False, True):
        text = draw.svg(GRAPHS[name], xray=xray)
        root = check_house_style(text)
        boxes = node_boxes(root)
        assert len(boxes) >= 3
        for i, a in enumerate(boxes):
            for b in boxes[:i]:
                assert not overlaps(a, b), (name, a, b)
        assert text == draw.svg(GRAPHS[name], xray=xray)


def test_agent_graph_content():
    root = check_house_style(draw.svg(GRAPHS["agent"]))
    assert sorted(texts(root)) == ["END", "START", "model",
                                   "tools"]
    dashed = [e for e in root.iter(NS + "path")
              if e.get("stroke-dasharray")]
    # model -> tools, model -> END, tools -> model
    assert len(dashed) == 3


def test_simulator_agent_with_the_shop_tools():
    support = create_agent(get_model("sim"), SUPPORT)
    text = draw.svg(support, highlight="tools")
    root = check_house_style(text)
    assert sorted(texts(root)) == ["END", "START", "model",
                                   "tools"]
    assert text == draw.svg(GRAPHS["agent"], highlight="tools")
    guarded = create_agent(
        get_model("sim"), SUPPORT, middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={"refund_order": True})])
    root = check_house_style(draw.svg(guarded))
    assert "HumanInTheLoopMiddleware" in texts(root)
    assert ".after_model" in texts(root)


def test_labels_highlight_and_title():
    text = draw.svg(GRAPHS["loop"], highlight=["check"],
                    title="Draft and check")
    root = check_house_style(text)
    words = texts(root)
    assert "retry" in words and "done" in words
    assert "Draft and check" in words
    lit = [e for e in root.iter(NS + "rect")
           if e.get("stroke") == "#1f6f8b"]
    assert len(lit) == 1 and lit[0].get("fill") == "#ccc"


def test_subgraph_xray_shows_a_labeled_frame():
    plain = texts(parse(draw.svg(GRAPHS["subgraph"]))[0])
    assert "research" in plain and "retrieve" not in plain
    root = parse(draw.svg(GRAPHS["subgraph"], xray=True))[0]
    inner = texts(root)
    assert "retrieve" in inner and "rerank" in inner
    assert "research" in inner  # the frame's label
    frames = [e for e in root.iter(NS + "rect")
              if e.get("stroke-dasharray")]
    assert len(frames) == 1
    fx, fy, fw, fh = (float(frames[0].get(k)) for k in (
        "x", "y", "width", "height"))
    for box in node_boxes(root):
        inside = (fx <= box[0] and box[0] + box[2] <= fx + fw
                  and fy <= box[1] and box[1] + box[3] <= fy + fh)
        assert inside or not overlaps(box, (fx, fy, fw, fh))


def test_get_graph_result_and_wider_viewbox():
    text = draw.svg(GRAPHS["fan"].get_graph(), width=900)
    root, w, _ = parse(text)
    assert w == 900
    sizes = [float(e.get("font-size")) for e in root.iter()
             if e.get("font-size")]
    assert min(sizes) >= 24  # 0.026 * 900 = 23.4


def test_long_names_wrap_not_shrink():
    lines = wrap("ModelCallLimitMiddleware.before_model", 21, 260)
    assert lines == ["ModelCallLimitMiddleware", ".before_model"]
    assert wrap("search_handbook_documents", 21, 120)[0] == (
        "search_")
    root = check_house_style(draw.svg(GRAPHS["big"]))
    assert len(node_boxes(root)) == 14


# --- sequence diagrams ------------------------------------------


def agent_messages():
    model = scripted(
        call("get_order", order_id="LL-10423"),
        [call("refund_order", order_id="LL-10423", amount=54.0),
         call("get_order", order_id="LL-10877")],
        "Refunded USD 54.00; LL-10877 is on its way.")
    agent = create_agent(model, [get_order, refund_order])
    return agent.invoke({"messages": [
        ("user", "Refund my stove on LL-10423, please.")]})


def test_sequence_from_a_real_agent_run():
    state = agent_messages()
    text = draw.sequence(state)
    root = check_house_style(text)
    words = " ".join(texts(root))
    for lane in ("user", "model", "tools"):
        assert lane in texts(root)
    assert "[1] get_order(" in words
    assert "[2] refund_order(" in words
    assert "Refund my stove" in words
    arrows = root.findall(NS + "polygon")
    assert len(arrows) == len(state["messages"]) + 1  # 2 calls
    bars = [e for e in root.iter(NS + "rect")
            if e.get("fill") == "#ccc"]
    assert len(bars) == 3  # one per tool call
    assert text == draw.sequence(state["messages"])


def test_sequence_truncates_and_names_lanes():
    messages = [
        HumanMessage("x" * 200),
        AIMessage("", tool_calls=[{"name": "get_order", "args": {
            "order_id": "LL-1"}, "id": "c1"}]),
        ToolMessage("boom", tool_call_id="c1", status="error"),
        AIMessage("Sorry.", name="agent"),
    ]
    text = draw.sequence(messages, lanes=("customer", "agent",
                                          "shop"), max_chars=20)
    root = check_house_style(text)
    words = texts(root)
    assert "customer" in words and "shop" in words
    assert any(w.endswith("...") for w in words)
    assert "error: boom" in words


def test_wrap_words_keeps_code_readable():
    lines = wrap_words("get_order(order_id='LL-10423')", 21, 200)
    assert lines == ["get_order(", "order_id='LL-10423')"]


# --- checkpoint timelines ---------------------------------------


def forked_history():
    g = StateGraph(S)
    for name in ("intake", "lookup", "answer"):
        g.add_node(name, lambda s, name=name: {
            "n": s["n"] + 1, "log": [name]})
    g.add_edge(START, "intake")
    g.add_edge("intake", "lookup")
    g.add_edge("lookup", "answer")
    g.add_edge("answer", END)
    app = g.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    app.invoke({"n": 1, "log": []}, config)
    old = [h for h in app.get_state_history(config)
           if h.next == ("lookup",)][0]
    fork = app.update_state(old.config, {"n": 10},
                            as_node="intake")
    app.invoke(None, fork)
    return list(app.get_state_history(config))


def test_timeline_with_a_fork():
    history = forked_history()
    text = draw.timeline(history, fields=("n", "log"))
    root = check_house_style(text)
    words = texts(root)
    firsts = [w for w in words if w.startswith("step ")]
    assert len(firsts) == len(history) == 8
    assert firsts[0] == "step -1 | wrote: input | next: START"
    assert "step 1 | wrote: intake | next: lookup" in firsts
    assert "step 2 | wrote: update_state | next: lookup" in firsts
    assert "n = 10" in words
    dots = root.findall(NS + "circle")
    assert len(dots) == 8
    assert sum(1 for d in dots if d.get("fill") == "#fff") == 1
    xs = {d.get("cx") for d in dots}
    assert len(xs) == 2  # two rails: the fork has its own
    assert text == draw.timeline(list(reversed(history)),
                                 fields=("n", "log"))


def test_timeline_messages_field_and_empty_history():
    agent = create_agent(
        scripted(call("get_order", order_id="LL-1"), "Done."),
        [get_order], checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "a"}}
    agent.invoke({"messages": [("user", "Where is LL-1?")]},
                 config)
    history = list(agent.get_state_history(config))
    root = check_house_style(draw.timeline(
        history, fields=("messages",)))
    words = " ".join(texts(root))
    assert "messages = 4 messages, last ai: 'Done.'" in words
    assert "wrote: tools" in words
    with pytest.raises(ValueError, match="empty"):
        draw.timeline([])


# --- files and determinism --------------------------------------


def test_save_writes_utf8_without_bom(tmp_path):
    text = draw.svg(GRAPHS["agent"])
    path = draw.save(text, tmp_path / "sub" / "agent.svg")
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw
    assert raw.decode("utf-8") == text


SCRIPT = """
from langchain.agents import create_agent
from larch import draw
from larch.models import scripted
from langchain_core.tools import tool

@tool
def get_order(order_id: str) -> dict:
    \"\"\"Look up an order by its id.\"\"\"
    return {}

print(draw.svg(create_agent(scripted("x"), [get_order]),
               highlight=["tools"]), end="")
"""


def test_fresh_processes_draw_identical_svg():
    outs = [subprocess.run([sys.executable, "-c", SCRIPT],
                           capture_output=True, text=True,
                           timeout=120, check=True).stdout
            for _ in range(2)]
    assert outs[0] == outs[1]
    assert outs[0] == draw.svg(GRAPHS["agent"],
                               highlight=["tools"])
    assert re.match(r'<svg xmlns="http://www.w3.org/2000/svg" '
                    r'viewBox="0 0 800 \d+"', outs[0])
