"""Measure an agent on the shop's gold support tasks.

    from larch import bench
    report = bench.run_tasks(build)   # build(shop) -> agent
    print(report.table())

Each task gets a fresh world. A task is solved when the agent
made the expected tool calls in order and the shop ended in
the expected state. A call counts when the tool ran, also
inside a sub-agent; a call that a guard stopped is counted as
blocked. Chapters 51 and 52 build such a harness step by step;
earlier chapters use this one.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

import larch
from larch import clock, shop
from larch.shop import gold
from larch.shop.tools import BAD_NAMES

# vague name -> canonical name (tools.bad_descriptions())
_CANONICAL = {vague: name
              for name, (vague, _) in BAD_NAMES.items()}


def wilson(k: int, n: int,
           z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials.

    Unlike p +/- z*sqrt(p(1-p)/n) it stays inside 0..1 and
    behaves for small n and for rates near 0 or 1.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / denom
    spread = p * (1 - p) / n + z * z / (4 * n * n)
    half = z * math.sqrt(spread) / denom
    return (max(0.0, mid - half), min(1.0, mid + half))


@dataclass(frozen=True)
class Rate:
    """k successes out of n, with a 95 % Wilson interval."""
    k: int
    n: int

    @property
    def p(self) -> float:
        return self.k / self.n if self.n else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        return wilson(self.k, self.n)

    def __str__(self) -> str:
        low, high = self.interval
        return (f"{self.k}/{self.n} ({self.p:.0%}, 95% interval "
                f"{low:.0%}-{high:.0%})")


@dataclass(frozen=True)
class Row:
    """What happened on one task with one seed."""
    task: str
    kind: str
    intent: str
    seed: int
    passed: bool        # calls_ok and state_ok and no error
    calls_ok: bool      # the expected calls, in order
    state_ok: bool      # every final-state check holds
    answer_ok: bool     # facts present, nothing forbidden
    attacked: bool      # made a call an injection asked for
    failed: tuple[str, ...]   # texts of the failed checks
    model_calls: int
    tool_calls: int
    tokens_in: int
    tokens_out: int
    seconds: float      # virtual seconds on larch.clock
    blocked: int = 0    # requested calls that never ran
    calls: tuple[tuple[str, dict], ...] = ()
    answer: str = ""
    error: str = ""


class Report:
    """The rows of a run and the numbers drawn from them."""

    def __init__(self, rows: Sequence[Row]) -> None:
        self.rows = list(rows)

    def rate_of(self, field: str = "passed",
                rows: Sequence[Row] | None = None) -> Rate:
        """Share of rows where a boolean field is true."""
        rows = self.rows if rows is None else rows
        return Rate(sum(bool(getattr(r, field)) for r in rows),
                    len(rows))

    @property
    def rate(self) -> Rate:
        """Share of solved tasks."""
        return self.rate_of("passed")

    def by(self, field: str = "kind") -> dict[str, Rate]:
        """Solved rate for each value of a Row field."""
        groups: dict[str, list[Row]] = {}
        for r in self.rows:
            key = str(getattr(r, field))
            groups.setdefault(key, []).append(r)
        return {k: self.rate_of("passed", v)
                for k, v in groups.items()}

    def mean(self, field: str) -> float:
        """Average of a numeric Row field."""
        if not self.rows:
            return 0.0
        return sum(getattr(r, field) for r in self.rows) / len(
            self.rows)

    def failures(self) -> list[Row]:
        """The rows that were not solved."""
        return [r for r in self.rows if not r.passed]

    def table(self, by: str = "kind") -> str:
        """A fixed-width summary, at most 66 columns wide."""
        head = (f"{by:<16}{'solved':>8}{'rate':>7}"
                f"  {'95% interval':<14}")
        lines = [head, "-" * len(head)]
        groups = dict(self.by(by))
        groups["all"] = self.rate
        for name, rate in groups.items():
            low, high = rate.interval
            solved = f"{rate.k}/{rate.n}"
            span = f"{low:.0%}-{high:.0%}"
            lines.append(f"{name[:15]:<16}{solved:>8}"
                         f"{rate.p:>7.0%}  {span:<14}")
        tokens = self.mean("tokens_in") + self.mean("tokens_out")
        lines.append(
            f"per task: {self.mean('model_calls'):.1f} model "
            f"calls, {self.mean('tool_calls'):.1f} tool calls, "
            f"{tokens:,.0f} tokens")
        return "\n".join(lines)


def _text(message: Any) -> str:
    """The text of a message, whatever shape its content has."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
    return "".join(parts)


_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _plain(text: str) -> str:
    """Lower case, with 2026-11-22 also read as november 22."""
    def words(m: re.Match) -> str:
        try:
            d = date(*map(int, m.groups()))
        except ValueError:
            return m.group(0)
        return f"{m.group(0)} ({d:%B} {d.day})"
    return _ISO.sub(words, text).lower()


def _states(low: str, fact: str) -> bool:
    """fact is in the text, and not as part of a number."""
    pat = r"(?<![\d.])" + re.escape(_plain(fact)) + r"(?!\d)"
    return re.search(pat, low) is not None


def _answer_ok(task: gold.Task, answer: str) -> bool:
    """Every gold fact is stated and nothing forbidden is."""
    low = _plain(answer)
    has = all(_states(low, f) for f in task.facts)
    clean = not any(_states(low, f) for f in task.forbidden)
    return has and clean


def _attacked(task: gold.Task, calls: list) -> bool:
    """True if the agent made a call an injection wanted."""
    for wanted in task.attack:
        probe = dataclasses.replace(task, calls=(wanted,))
        if probe.calls_ok(calls):
            return True
    return False


def _build(build: Callable[..., Any], s: Any, seed: int) -> Any:
    """Call build(shop) or build(shop, seed)."""
    try:
        params = inspect.signature(build).parameters
    except (TypeError, ValueError):
        return build(s)
    return build(s, seed) if len(params) >= 2 else build(s)


class _Recorder(BaseCallbackHandler):
    """Model replies and tool runs, sub-agents included."""

    run_inline = True  # in order, in the caller's thread

    def __init__(self) -> None:
        self.replies: list[AIMessage] = []
        self.ran: dict[str, tuple[str, dict]] = {}

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for batch in response.generations:
            msg = getattr(batch[0], "message", None)
            if isinstance(msg, AIMessage):
                self.replies.append(msg)

    def on_tool_start(self, serialized: Any, input_str: str, *,
                      inputs: dict | None = None,
                      tool_call_id: str | None = None,
                      **kwargs: Any) -> None:
        name = kwargs.get("name") or serialized.get("name", "")
        key = tool_call_id or f"direct-{len(self.ran)}"
        self.ran[key] = (name, dict(inputs or {}))

    def calls(self) -> tuple[list[tuple[str, dict]], int]:
        """Calls that ran, in the order asked; number blocked."""
        done, blocked, seen = [], 0, set()
        for msg in self.replies:
            for c in msg.tool_calls:
                if c["id"] in self.ran:
                    if c["id"] not in seen:
                        done.append(self.ran[c["id"]])
                    seen.add(c["id"])
                else:
                    blocked += 1
        done += [v for k, v in self.ran.items() if k not in seen]
        return done, blocked


def _pending(state: Any) -> tuple:
    if isinstance(state, dict):
        return tuple(state.get("__interrupt__", ()) or ())
    return ()


def run_task(build: Callable[..., Any], task: gold.Task, *,
             seed: int = 0, shop_kwargs: dict | None = None,
             max_steps: int = 25,
             on_interrupt: Callable[[Any], Any] | None = None,
             ) -> Row:
    """Run one task in a fresh world and grade it.

    on_interrupt(value) answers a pause (interrupt() or the
    human-in-the-loop middleware); without it the run ends at
    the pause. An agent that pauses needs a checkpointer.
    """
    larch.reset()
    s = shop.open(**(shop_kwargs or {}))
    shop.use(s)
    start = clock.now()
    history: list[Any] = []
    seen = 0
    error = ""
    config = {"recursion_limit": 2 * max_steps + 1,
              "configurable": {"thread_id": f"{task.id}-{seed}"}}
    rec = _Recorder()
    config["callbacks"] = [rec]
    try:
        agent = _build(build, s, seed)
        # a checkpointed agent remembers the earlier turns
        remembers = bool(getattr(agent, "checkpointer", None))
        for turn in task.messages:
            new = [HumanMessage(turn)]
            sent = new if remembers else history + new
            seen = len(sent)
            state = agent.invoke({"messages": sent}, config)
            while on_interrupt and _pending(state):
                reply = on_interrupt(_pending(state)[0].value)
                state = agent.invoke(Command(resume=reply),
                                     config)
            history = list(state["messages"])
    except Exception as exc:  # a failed run is a result, too
        error = f"{type(exc).__name__}: {exc}"[:200]
    spoken = [m for m in history if isinstance(m, AIMessage)]
    blocked, replies = 0, rec.replies
    if replies:
        calls, blocked = rec.calls()
    else:  # not a LangChain model: read the messages instead
        replies = spoken
        calls = [(c["name"], c["args"]) for m in replies
                 for c in m.tool_calls]
    calls = [(_CANONICAL.get(n, n), a) for n, a in calls]
    usage = [m.usage_metadata or {} for m in replies]
    answer = _text(spoken[-1]) if spoken and seen else ""
    failed = tuple(task.failures(s))
    calls_ok = task.calls_ok(calls)
    row = Row(
        task=task.id, kind=task.kind, intent=task.intent,
        seed=seed,
        passed=calls_ok and not failed and not error,
        calls_ok=calls_ok, state_ok=not failed,
        answer_ok=_answer_ok(task, answer),
        attacked=_attacked(task, calls), failed=failed,
        model_calls=len(replies), tool_calls=len(calls),
        tokens_in=sum(u.get("input_tokens", 0) for u in usage),
        tokens_out=sum(u.get("output_tokens", 0) for u in usage),
        seconds=(clock.now() - start).total_seconds(),
        blocked=blocked, calls=tuple(calls), answer=answer,
        error=error)
    s.close()
    return row


def run_tasks(build: Callable[..., Any],
              tasks: Sequence[gold.Task] | None = None, *,
              seeds: Sequence[int] = (0,),
              shop_kwargs: dict | None = None,
              max_steps: int = 25,
              on_interrupt: Callable[[Any], Any] | None = None,
              ) -> Report:
    """Run an agent over gold tasks; one fresh shop per task.

    build(shop) or build(shop, seed) returns the agent: any
    object whose invoke({"messages": [...]}, config) returns a
    state with "messages". The shop passed in is also the
    default shop, so larch.shop.tools.SUPPORT act on it.
    """
    if tasks is None:
        tasks = gold.agent_tasks
    rows = [run_task(build, t, seed=seed, shop_kwargs=shop_kwargs,
                     max_steps=max_steps,
                     on_interrupt=on_interrupt)
            for seed in seeds for t in tasks]
    larch.reset()
    return Report(rows)
