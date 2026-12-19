"""Message-sequence diagrams from a list of LangChain messages.

One vertical lane per party (user, model, tools by default) and
one horizontal arrow per message, top to bottom in order: human
messages go from the user to the model, tool calls from the
model to the tools, tool results back (dashed), and answers back
to the user (dashed). A bar on the tools lane spans each call
and its result; parallel calls are numbered [1], [2], ...
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    convert_to_messages,
)

from larch.draw.canvas import (
    BLACK,
    DARK,
    GRAY,
    LIGHT,
    PALE,
    Svg,
    clean,
    min_font,
    num,
    text_width,
    truncate,
    wrap_words,
)


GLUE = chr(1)  # a stand-in for spaces that must not break


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return clean(content)
    return clean(" ".join(
        b if isinstance(b, str) else str(b.get("text", ""))
        for b in content
        if isinstance(b, str) or b.get("type") == "text"))


def _value(v: Any) -> str:
    if isinstance(v, str):
        return "'" + v + "'"
    return json.dumps(v, separators=(",", ":"), default=str)


def call_label(call: dict[str, Any]) -> str:
    """A tool call as name(arg='value', ...)."""
    args = ", ".join(f"{k}={_value(v)}"
                     for k, v in (call.get("args") or {}).items())
    return clean(f"{call.get('name', '?')}({args})")


def _rows(messages: list[BaseMessage], n_lanes: int,
          lanes: tuple[str, ...]) -> list[dict[str, Any]]:
    """One row per arrow: from, to, label, style, call id."""
    rows: list[dict[str, Any]] = []
    tools = 2 if n_lanes > 2 else None
    caller: dict[str, int] = {}  # tool call id -> lane of caller
    many = any(isinstance(m, AIMessage) and len(m.tool_calls) > 1
               for m in messages)
    number: dict[str, int] = {}

    def lane_of(m: BaseMessage, default: int) -> int:
        name = getattr(m, "name", None)
        return lanes.index(name) if name in lanes else default

    for m in messages:
        if isinstance(m, (HumanMessage, SystemMessage)):
            text = _text(m)
            if isinstance(m, SystemMessage):
                text = "[system] " + text
            rows.append({"a": lane_of(m, 0), "b": 1,
                         "text": text, "reply": False})
        elif isinstance(m, AIMessage):
            me = lane_of(m, 1)
            if _text(m):
                rows.append({"a": me, "b": 0, "text": _text(m),
                             "reply": True})
            for call in m.tool_calls:
                if tools is None:
                    continue
                number[call["id"]] = len(number) + 1
                caller[call["id"]] = me
                tag = f"[{number[call['id']]}] " if many else ""
                rows.append({"a": me, "b": tools, "reply": False,
                             "text": call_label(call), "tag": tag,
                             "open": call["id"]})
        elif isinstance(m, ToolMessage) and tools is not None:
            cid = m.tool_call_id
            tag = (f"[{number[cid]}] " if many and cid in number
                   else "")
            text = _text(m)
            if getattr(m, "status", "") == "error":
                text = "error: " + text
            rows.append({"a": tools, "b": caller.get(cid, 1),
                         "text": text, "reply": True, "tag": tag,
                         "close": cid})
    return rows


def sequence(
    messages: Any,
    *,
    width: int = 800,
    lanes: tuple[str, ...] = ("user", "model", "tools"),
    max_chars: int = 34,
) -> str:
    """SVG of a conversation as a message-sequence diagram.

    messages:  LangChain messages (or a state dict with them)
    lanes:     names of the parties, left to right; an AI or human
               message whose `name` is a lane goes from that lane
    max_chars: labels are cut to this many characters
    """
    if isinstance(messages, dict):
        messages = messages["messages"]
    messages = convert_to_messages(list(messages))
    W = width
    k = W / 800
    small = min_font(W)
    head_f = max(small, round(0.03 * W))
    lh = small * 1.2
    margin = 16 * k
    n = len(lanes)
    head_w = [max(text_width(clean(x), head_f, True) + 32 * k,
                  110 * k) for x in lanes]
    span = W - 2 * margin - head_w[0] / 2 - head_w[-1] / 2
    xs = [margin + head_w[0] / 2 + i * span / max(1, n - 1)
          for i in range(n)]
    if n == 1:
        xs = [W / 2]
    c = Svg(W)
    head_h = head_f * 1.2 + 18 * k
    rows = _rows(messages, n, tuple(lanes))
    # rows: labels above arrows; wrap to the room between lanes
    y = margin + head_h + 26 * k
    bar_w = 14 * k
    open_bars: dict[str, list[float]] = {}  # id -> [x, y0]
    bars: list[tuple[float, float, float]] = []
    arrows: list[tuple[Any, ...]] = []
    labels: list[tuple[float, float, str, bool]] = []
    for row in rows:
        a, b = xs[row["a"]], xs[row["b"]]
        # a label may reach past a lane, but not over a tool bar
        ends = []
        for i, x in ((row["a"], a), (row["b"], b)):
            reach = -bar_w * 1.5 if i == 2 else 10 * k
            ends.append(x + (reach if x == max(a, b) else -reach))
        room = max(max(ends) - min(ends), 200 * k)
        text = truncate(row["text"], max_chars)
        # GLUE keeps "[2] name(" together while wrapping
        tag = row.get("tag", "").replace(" ", GLUE)
        lines = [x.replace(GLUE, " ") for x in wrap_words(
            tag + text, small, room)]
        mid = (min(ends) + max(ends)) / 2
        half = max(text_width(x, small) for x in lines) / 2
        mid = min(max(mid, margin + half), W - margin - half)
        for i, line in enumerate(lines):
            labels.append((mid, y + lh / 2 + i * lh, line,
                           row["reply"]))
        y_arrow = y + len(lines) * lh + 10 * k
        if row.get("open"):
            slot = len(open_bars)
            open_bars[row["open"]] = [b + slot * bar_w, y_arrow]
            b = b + slot * bar_w - bar_w / 2
        if row.get("close") in open_bars:
            bx, y0 = open_bars.pop(row["close"])
            bars.append((bx, y0, y_arrow))
            a = bx - bar_w / 2
        arrows.append((a, b, y_arrow, row["reply"]))
        y = y_arrow + 22 * k
    for bx, y0 in open_bars.values():  # calls never answered
        bars.append((bx, y0, y0 + 20 * k))
    bottom = y + 6 * k
    # lanes: header boxes and dashed lifelines
    for x, name, w in zip(xs, lanes, head_w):
        c.rect(x - w / 2, margin, w, head_h, rx=9 * k, fill=PALE,
               stroke=BLACK, sw=2 * k)
        c.text(x, margin + head_h / 2, clean(name), head_f,
               bold=True)
        c.path(f"M{num(x)},{num(margin + head_h)} V{num(bottom)}",
               stroke=GRAY, sw=2 * k,
               dash=f"{num(6 * k)} {num(6 * k)}")
    for bx, y0, y1 in bars:
        c.rect(bx - bar_w / 2, y0 - 6 * k, bar_w,
               y1 - y0 + 12 * k, fill=LIGHT, stroke=DARK,
               sw=1.5 * k)
    arrow = 13 * k
    dashes = f"{num(9 * k)} {num(6 * k)}"
    for a, b, ya, reply in arrows:
        s = 1 if b > a else -1
        c.path(f"M{num(a)},{num(ya)} H{num(b - s * arrow * 0.8)}",
               stroke=DARK if reply else BLACK, sw=2.2 * k,
               dash=dashes if reply else None)
        c.arrow(b, ya, s, 0, arrow, fill=DARK if reply else BLACK)
    for x, y_mid, line, reply in labels:  # on white, over lanes
        w = text_width(line, small) + 10 * k
        c.rect(x - w / 2, y_mid - lh / 2, w, lh, fill="#fff",
               stroke=None)
        c.text(x, y_mid, line, small,
               fill=DARK if reply else BLACK)
    return c.render(bottom + margin)
