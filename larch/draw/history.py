"""Checkpoint histories drawn as a timeline, oldest at the top.

Input: the snapshots of `graph.get_state_history(config)` (any
order). Each checkpoint gets one row: a dot on a rail at the
left and a box with its step, the node(s) whose writes it holds,
what runs next, and the state fields you select. A fork (time
travel: `update_state` on an old checkpoint, then resuming)
opens a new rail to the right, joined to the checkpoint it grew
from, as parent ids show. Dots of checkpoints written by
`update_state` are hollow.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import BaseMessage

from larch.draw.canvas import (
    BLACK,
    DARK,
    GRAY,
    Svg,
    clean,
    min_font,
    num,
    shorten,
)


def _cid(config: Any) -> str | None:
    if not config:
        return None
    return config.get("configurable", {}).get("checkpoint_id")


def _node(name: str) -> str:
    names = {"__start__": "START", "__end__": "END"}
    return names.get(name, name)


def _summary(value: Any) -> str:
    """A short, deterministic text for a state value."""
    if isinstance(value, list) and value and all(
            isinstance(m, BaseMessage) for m in value):
        last = value[-1]
        text = (last.content if isinstance(last.content, str)
                else "")
        calls = getattr(last, "tool_calls", None)
        if calls:
            text = "calls " + ", ".join(c["name"] for c in calls)
        return (f"{len(value)} messages, last {last.type}: "
                f"{clean(text)!r}")
    if isinstance(value, BaseMessage):
        return f"{value.type}: {clean(value.content)!r}"
    if isinstance(value, str):
        return repr(clean(value))
    try:
        return clean(json.dumps(value, default=str,
                                separators=(", ", ": ")))
    except (TypeError, ValueError):
        return clean(repr(value))


def describe(history: Any) -> list[dict[str, Any]]:
    """Rows of a timeline: step, writer, next, lane, parent."""
    snaps = list(history)
    # oldest first: by creation time, else reverse of input
    snaps = [s for _, s in sorted(
        enumerate(reversed(snaps)),
        key=lambda p: (p[1].created_at or "", p[0]))]
    by_id = {_cid(s.config): s for s in snaps}
    rows, lane_of = [], {}
    children: dict[str | None, int] = {}
    lanes = 0
    for s in snaps:
        me, parent = _cid(s.config), _cid(s.parent_config)
        meta = s.metadata or {}
        source = meta.get("source", "")
        if parent in lane_of and children.get(parent, 0) == 0:
            lane = lane_of[parent]  # first child: same rail
        elif parent in lane_of or not rows:
            lane, lanes = lanes, lanes + 1
        else:
            lane = 0
        lanes = max(lanes, lane + 1)
        children[parent] = children.get(parent, 0) + 1
        lane_of[me] = lane
        if source == "input":
            wrote = "input"
        elif source in ("update", "fork"):
            wrote = ("update_state" if source == "update"
                     else "fork")
        else:
            p = by_id.get(parent)
            tasks = p.tasks if p else ()
            names = [_node(t.name) for t in tasks]
            wrote = ", ".join(names) or "?"
        after = ", ".join(_node(x) for x in s.next) or "END"
        if s.interrupts:
            after += " (interrupted)"
        rows.append({"id": me, "parent": parent, "lane": lane,
                     "step": meta.get("step", "?"),
                     "source": source, "wrote": wrote,
                     "next": after, "values": s.values})
    return rows


def timeline(
    history: Any,
    *,
    width: int = 800,
    fields: tuple[str, ...] | list[str] = (),
) -> str:
    """SVG of a thread's checkpoints, oldest at the top.

    history: snapshots from graph.get_state_history(config)
    fields:  state keys to print under each checkpoint
    """
    rows = describe(history)
    if not rows:
        raise ValueError(
            "the history is empty: was the graph compiled with "
            "a checkpointer, and is the thread_id in the config "
            "the one you ran?")
    W = width
    k = W / 800
    small = min_font(W)
    head = max(small, round(0.0275 * W))
    lh = small * 1.25
    margin = 16 * k
    n_lanes = max([r["lane"] for r in rows], default=0) + 1
    rail = margin + 18 * k
    lane_gap = 36 * k
    box_x = rail + (n_lanes - 1) * lane_gap + 30 * k
    box_w = W - margin - box_x
    c = Svg(W)
    y = margin
    dots: dict[Any, tuple[float, float]] = {}
    boxes = []
    for r in rows:
        lines = [f"step {r['step']} | wrote: {r['wrote']} | "
                 f"next: {r['next']}"]
        values = (r["values"] if isinstance(r["values"], dict)
                  else {})
        for name in fields:
            text = (_summary(values[name]) if name in values
                    else "(not set)")
            lines.append(f"{name} = {text}")
        h = head * 1.25 + (len(lines) - 1) * lh + 16 * k
        boxes.append((y, h, lines, r))
        dots[r["id"]] = (rail + r["lane"] * lane_gap,
                         y + 8 * k + head * 0.62)
        y += h + 14 * k
    height = y - 14 * k + margin
    # connections first, so that dots sit on top
    for r in rows:
        if r["parent"] not in dots:
            continue
        (px, py), (cx, cy) = dots[r["parent"]], dots[r["id"]]
        if abs(px - cx) < 0.01:
            d = f"M{num(px)},{num(py)} V{num(cy)}"
        else:
            bend = py + 40 * k
            d = (f"M{num(px)},{num(py)} C{num(px)},{num(bend)} "
                 f"{num(cx)},{num(py)} {num(cx)},{num(bend)} "
                 f"V{num(cy)}")
        c.path(d, stroke=DARK, sw=3 * k)
    for top, h, lines, r in boxes:
        c.rect(box_x, top, box_w, h, rx=8 * k, fill="#fff",
               stroke=GRAY, sw=1.5 * k)
        x0 = box_x + 12 * k
        room = box_w - 24 * k
        c.text(x0, top + 8 * k + head * 0.62,
               shorten(lines[0], head, room), head,
               anchor="start")
        for i, line in enumerate(lines[1:]):
            c.text(x0, top + 8 * k + head * 1.25 + lh * (i + 0.5),
                   shorten(line, small, room), small,
                   anchor="start", fill=DARK)
        x, yd = dots[r["id"]]
        hollow = r["source"] in ("update", "fork")
        c.circle(x, yd, 9 * k, fill="#fff" if hollow else BLACK,
                 stroke=BLACK, sw=3 * k)
        c.path(f"M{num(x + 12 * k)},{num(yd)} H{num(box_x)}",
               stroke=GRAY, sw=1.5 * k,
               dash=f"{num(4 * k)} {num(4 * k)}")
    return c.render(height)
