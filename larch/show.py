"""Printers that keep output within the 66 columns of a page.

    show(result)        a conversation, state or message
    show_stream(parts)  LangGraph stream parts (version="v2")
    rule("title")       a titled separator line
    table(rows, headers)  a fixed-width table

Every listing of the book prints through these.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
    convert_to_messages,
)

WIDTH = 66
PAD = 7  # width of the role column: "system "

_ROLES = {"human": "human", "ai": "ai", "tool": "tool",
          "system": "system", "AIMessageChunk": "ai"}


def _wrap(text: str, width: int, indent: int = 0) -> list[str]:
    """Wrap text (keeping its line breaks) to a width."""
    out: list[str] = []
    for line in str(text).splitlines() or [""]:
        out.extend(textwrap.wrap(
            line, width=max(10, width - indent),
            break_on_hyphens=False, replace_whitespace=False,
        ) or [""])
    return out


def _labeled(label: str, text: str, width: int) -> list[str]:
    lines = _wrap(text, width, PAD)
    head = f"{label:<{PAD - 1}} "[:PAD]
    rest = [" " * PAD + ln for ln in lines[1:]]
    return [head + lines[0]] + rest


def fmt_call(call: dict[str, Any]) -> str:
    """A tool call as name(arg=value, ...)."""
    args = call.get("args") or {}
    if isinstance(args, str):
        return f"{call.get('name')}({args})"
    inner = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{call.get('name')}({inner})"


def _clip(text: str, width: int, max_lines: int) -> str:
    lines = _wrap(" ".join(str(text).split()), width, PAD)
    if len(lines) <= max_lines:
        return "\n".join(lines)
    kept = lines[:max_lines]
    kept[-1] = kept[-1][: width - PAD - 4] + " ..."
    return "\n".join(kept)


def message_lines(m: BaseMessage, width: int = WIDTH,
                  usage: bool = False,
                  tool_lines: int = 2) -> list[str]:
    """The printed lines of one message."""
    role = _ROLES.get(m.type, m.type)
    out: list[str] = []
    if isinstance(m, ToolMessage):
        name = m.name or "tool"
        if m.status == "error":
            name += " (error)"
        body = m.content if isinstance(m.content, str) else \
            json.dumps(m.content)
        return _labeled(role, f"{name}: " + _clip(
            body, width - len(name) - 2, tool_lines), width)
    content = m.content
    parts: list[str] = []
    if isinstance(content, str):
        if content:
            parts.append(content)
    else:
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif block.get("type") == "reasoning":
                parts.append("(thinking) " + str(
                    block.get("reasoning", "")))
    if isinstance(m, AIMessage):
        parts.extend(fmt_call(c) for c in m.tool_calls)
    for i, p in enumerate(parts or [""]):
        out.extend(_labeled(role if i == 0 else "", p, width))
    if usage and isinstance(m, AIMessage) and m.usage_metadata:
        u = m.usage_metadata
        out.append(" " * PAD + f"[tokens: in {u['input_tokens']}"
                   f", out {u['output_tokens']}]")
    return out


def _as_messages(x: Any) -> list[BaseMessage] | None:
    if isinstance(x, BaseMessage):
        return [x]
    if isinstance(x, (list, tuple)) and x and all(
            isinstance(m, (BaseMessage, tuple, dict)) for m in x):
        try:
            return convert_to_messages(list(x))
        except (ValueError, TypeError, NotImplementedError):
            return None
    return None


def show(x: Any, width: int = WIDTH, usage: bool = False,
         tool_lines: int = 2) -> None:
    """Print a conversation, agent state, message or value."""
    for line in show_lines(x, width, usage, tool_lines):
        print(line)


def show_lines(x: Any, width: int = WIDTH, usage: bool = False,
               tool_lines: int = 2) -> list[str]:
    """The lines that `show` prints."""
    interrupts: Sequence[Any] = ()
    if hasattr(x, "value") and hasattr(x, "interrupts"):
        x, interrupts = x.value, x.interrupts  # GraphOutput (v2)
    out: list[str] = []
    messages = _as_messages(x)
    if messages is not None:
        for m in messages:
            out.extend(message_lines(m, width, usage, tool_lines))
    elif isinstance(x, dict):
        if "messages" in x:
            out.extend(show_lines(x["messages"], width, usage,
                                  tool_lines))
        for key, value in x.items():
            if key == "messages":
                continue
            if key == "__interrupt__":
                interrupts = list(interrupts) + list(value)
                continue
            out.extend(_labeled(f"{key}:", _short(value, width),
                                width)
                       if len(key) < PAD - 1 else
                       _wrap(f"{key}: {_short(value, width)}",
                             width))
    else:
        out.extend(_wrap(_short(x, width), width))
    for it in interrupts:
        value = getattr(it, "value", it)
        out.extend(_wrap("interrupt: " + _short(value, width),
                         width))
    return out


def _short(value: Any, width: int) -> str:
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump"):
        return repr(value)
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return repr(value)


# ---------------------------------------------------------------
# Streams
# ---------------------------------------------------------------


class _Writer:
    """Writes words inline, wrapping at the page width."""

    def __init__(self, width: int) -> None:
        self.width = width
        self.col = 0
        self.label: str | None = None

    def start(self, label: str) -> None:
        if self.col:
            print()
        print(f"{label:<{PAD - 1}} "[:PAD], end="")
        self.col = PAD
        self.label = label

    def write(self, text: str) -> None:
        for i, piece in enumerate(text.split("\n")):
            if i:
                print()
                print(" " * PAD, end="")
                self.col = PAD
            for word in _pieces(piece):
                if self.col + len(word.rstrip()) > self.width \
                        and self.col > PAD:
                    print()
                    print(" " * PAD, end="")
                    self.col = PAD
                    word = word.lstrip()
                print(word, end="")
                self.col += len(word)

    def line(self, text: str) -> None:
        self.end()
        print(text)

    def end(self) -> None:
        if self.col:
            print()
        self.col = 0
        self.label = None


def _pieces(text: str) -> list[str]:
    """Words with their leading spaces."""
    out: list[str] = []
    word = ""
    for ch in text:
        if ch == " " and word.strip():
            out.append(word)
            word = ""
        word += ch
    if word:
        out.append(word)
    return out


def _normalize(
    part: Any, mode: str | None
) -> tuple[str, Any, tuple]:
    """(mode, data, namespace) of any stream item."""
    if isinstance(part, dict) and {"type", "data"} <= set(part):
        ns = tuple(part.get("ns", ()))
        return part["type"], part["data"], ns
    if isinstance(part, AIMessageChunk):
        return "messages", (part, {}), ()
    if isinstance(part, tuple):
        if len(part) == 3 and isinstance(part[1], str):
            return part[1], part[2], tuple(part[0])
        if len(part) == 2 and isinstance(part[0], str) and \
                part[0] in ("values", "updates", "messages",
                            "custom", "tools", "checkpoints",
                            "tasks", "debug"):
            return part[0], part[1], ()
        if len(part) == 2 and isinstance(part[0], BaseMessage):
            return "messages", part, ()
    return mode or "values", part, ()


def show_stream(parts: Iterable[Any], mode: str | Sequence[str]
                | None = None, width: int = WIDTH,
                tool_lines: int = 1) -> None:
    """Print stream parts as they arrive.

    Works with `graph.stream(..., version="v2")` parts, the
    older tuple forms, and a chat model's own `stream()`.
    `mode` keeps only the named stream mode(s).
    """
    keep = {mode} if isinstance(mode, str) else (
        set(mode) if mode else None)
    w = _Writer(width)
    pending: dict[str, AIMessageChunk] = {}
    current: str | None = None

    labels: dict[str, str] = {}

    def flush(msg_id: str | None) -> None:
        chunk = pending.pop(msg_id or "", None)
        label = labels.pop(msg_id or "", "ai")
        if chunk is None:
            return
        for c in chunk.tool_calls:
            w.end()
            for ln in _labeled(label, fmt_call(c), width):
                print(ln)

    for part in parts:
        kind, data, ns = _normalize(part, None if keep is None
                                    else next(iter(keep)))
        if keep is not None and kind not in keep:
            continue
        where = "/".join(n.split(":")[0] for n in ns)
        prefix = f"[{where}] " if where else ""
        if kind == "messages":
            msg, meta = data
            node = (meta or {}).get("langgraph_node", "")
            key = msg.id or ""
            if isinstance(msg, AIMessageChunk):
                if key != current:
                    flush(current)
                    current = key
                    labels[key] = prefix + (node or "ai")
                pending[key] = pending[key] + msg if key in \
                    pending else msg
                text = msg.text
                if text:
                    if w.label != labels[key]:
                        w.start(labels[key])
                    w.write(text)
                if msg.chunk_position == "last":
                    flush(key)
                    current = None
            else:
                flush(current)
                current = None
                w.end()
                for ln in message_lines(msg, width,
                                        tool_lines=tool_lines):
                    print(prefix + ln if prefix else ln)
            continue
        flush(current)
        current = None
        w.end()
        for ln in _part_lines(kind, data, width, tool_lines):
            print(prefix + ln if prefix else ln)
    flush(current)
    w.end()


def _part_lines(kind: str, data: Any, width: int,
                tool_lines: int) -> list[str]:
    if kind == "updates" and isinstance(data, dict):
        out: list[str] = []
        for node, update in data.items():
            if node == "__interrupt__":
                for it in update:
                    out.extend(_wrap("interrupt: " + _short(
                        getattr(it, "value", it), width), width))
                continue
            out.append(f"{node}:")
            if not update:
                out.append(" " * PAD + "(no update)")
                continue
            if not isinstance(update, dict):
                update = {"value": update}
            for key, value in update.items():
                if key == "messages":
                    msgs = value if isinstance(value, list) \
                        else [value]
                    for m in _as_messages(msgs) or []:
                        lines = message_lines(
                            m, width - 2, tool_lines=tool_lines)
                        out.extend("  " + ln for ln in lines)
                else:
                    out.extend("  " + ln for ln in _wrap(
                        f"{key}: {_short(value, width)}",
                        width - 2))
        return out
    if kind == "values":
        msgs = data.get("messages") if isinstance(data, dict) \
            else None
        if msgs:
            last = message_lines(msgs[-1], width, tool_lines=1)
            return [f"values: {len(msgs)} messages, last:"] + last
        return _wrap("values: " + _short(data, width), width)
    if kind == "custom":
        return _wrap("custom: " + _short(data, width), width)
    if kind == "tools" and isinstance(data, dict):
        event = data.get("event", "?")
        name = data.get("tool_name", "")
        rest = next((data[k] for k in (
            "input", "output", "message", "delta") if k in data),
            "")
        if isinstance(rest, BaseMessage):
            rest = rest.content
        text = f"tools: {event} {name} {_short(rest, width)}"
        return _wrap(text, width)
    if kind == "checkpoints" and isinstance(data, dict):
        return [f"checkpoint: next={data.get('next')}"]
    if kind == "tasks" and isinstance(data, dict):
        state = "result" if "result" in data or "error" in data \
            else "start"
        return [f"task: {data.get('name')} ({state})"]
    return _wrap(f"{kind}: " + _short(data, width), width)


# ---------------------------------------------------------------
# Rules and tables
# ---------------------------------------------------------------


def rule(title: str = "", width: int = WIDTH) -> None:
    """Print a separator line, with a title if given."""
    if not title:
        print("-" * width)
        return
    head = f"-- {title} "
    print(head + "-" * max(3, width - len(head)))


def _cell(x: Any, floatfmt: str) -> str:
    if isinstance(x, bool) or x is None:
        return str(x)
    if isinstance(x, float):
        return format(x, floatfmt)
    return " ".join(str(x).split())


def table_lines(rows: Iterable[Any],
                headers: Sequence[str] | None = None,
                width: int = WIDTH,
                floatfmt: str = ".2f") -> list[str]:
    """The lines that `table` prints."""
    rows = list(rows)
    if rows and isinstance(rows[0], dict):
        headers = list(headers or rows[0].keys())
        rows = [[r.get(h) for h in headers] for r in rows]
    rows = [list(r) for r in rows]
    n = max([len(headers or [])] + [len(r) for r in rows])
    heads = [str(h) for h in (headers or [""] * n)]
    def is_number(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(
            x, bool)

    numeric = []
    for i in range(n):
        column = [r[i] for r in rows
                  if i < len(r) and r[i] is not None]
        numeric.append(bool(column) and all(
            is_number(x) for x in column))
    cells = [[_cell(r[i], floatfmt) if i < len(r) else ""
              for i in range(n)] for r in rows]
    widths = [max([len(heads[i])] + [len(c[i]) for c in cells])
              for i in range(n)]
    while sum(widths) + 2 * (n - 1) > width and max(widths) > 4:
        widths[widths.index(max(widths))] -= 1

    def fit(text: str, i: int) -> str:
        if len(text) > widths[i]:
            text = text[: widths[i] - 2] + ".."
        return text.rjust(widths[i]) if numeric[i] else \
            text.ljust(widths[i])

    lines = []
    if headers:
        lines.append("  ".join(fit(h, i) for i, h in
                               enumerate(heads)).rstrip())
        lines.append("  ".join("-" * w for w in widths))
    for c in cells:
        lines.append("  ".join(fit(t, i) for i, t in
                               enumerate(c)).rstrip())
    return lines


def table(rows: Iterable[Any],
          headers: Sequence[str] | None = None,
          width: int = WIDTH, floatfmt: str = ".2f") -> None:
    """Print rows (lists or dicts) as a fixed-width table."""
    for line in table_lines(rows, headers, width, floatfmt):
        print(line)
