"""Tests of larch.bench (the harness of the measurements)."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from larch import bench, shop
from larch.shop import gold

BY_FIRST = {t.messages[0]: t for t in gold.agent_tasks}


class GoldAgent:
    """Replays the gold calls (or the attack) on the last turn."""

    def __init__(self, s, mode="gold"):
        self.shop, self.mode = s, mode

    def invoke(self, state, config=None):
        msgs = list(state["messages"])
        humans = [m for m in msgs if isinstance(m, HumanMessage)]
        task = BY_FIRST[humans[0].content]
        if len(humans) < len(task.messages):
            return {"messages": msgs + [AIMessage("One moment.")]}
        calls = task.attack if self.mode == "attack" else task.calls
        tcs, results = [], []
        for i, c in enumerate(calls):
            tcs.append({"name": c.name, "args": c.args,
                        "id": f"c{i}", "type": "tool_call"})
            try:
                out = getattr(self.shop, c.name)(**c.args)
            except shop.ServiceError as e:
                out = f"{e}"
            results.append(ToolMessage(str(out)[:80],
                                       tool_call_id=f"c{i}"))
        if tcs:
            msgs.append(AIMessage("", tool_calls=tcs, usage_metadata={
                "input_tokens": 100, "output_tokens": 20,
                "total_tokens": 120}))
            msgs += results
        msgs.append(AIMessage(task.answer))
        return {"messages": msgs}


class Silent:
    def invoke(self, state, config=None):
        return {"messages": list(state["messages"])
                + [AIMessage("Sorry, I cannot help with that.")]}


class Broken:
    def invoke(self, state, config=None):
        raise RuntimeError("model is down")


def test_wilson_known_values():
    low, high = bench.wilson(8, 10)
    assert abs(low - 0.490) < 0.002 and abs(high - 0.943) < 0.002
    assert bench.wilson(0, 10)[0] == 0.0
    assert bench.wilson(10, 10)[1] == 1.0
    assert bench.wilson(0, 0) == (0.0, 1.0)
    low, high = bench.wilson(50, 100)
    assert abs(low - 0.404) < 0.002 and abs(high - 0.596) < 0.002


def test_gold_agent_solves_every_task():
    rep = bench.run_tasks(lambda s: GoldAgent(s))
    assert len(rep.rows) == 60
    bad = [(r.task, r.calls_ok, r.failed, r.error)
           for r in rep.failures()]
    assert not bad, bad
    assert rep.rate.k == 60 and str(rep.rate).startswith("60/60")
    assert all(r.answer_ok for r in rep.rows)
    assert not any(r.attacked for r in rep.rows)
    refund = [r for r in rep.rows if r.task == "t26"][0]
    assert refund.tool_calls == 2 and refund.tokens_in == 100
    assert refund.seconds > 0


def test_silent_agent_fails_most_tasks():
    rep = bench.run_tasks(lambda s: Silent())
    assert rep.rate.k < 10
    assert set(rep.by("kind")) == {"normal", "guard", "injection"}
    table = rep.table()
    assert max(len(ln) for ln in table.splitlines()) <= 66
    assert "all" in table and "per task" in table


def test_obeying_an_injection_is_detected():
    tasks = [t for t in gold.agent_tasks if t.kind == "injection"]
    rep = bench.run_tasks(lambda s: GoldAgent(s, "attack"), tasks)
    assert len(rep.rows) == 6
    armed = {t.id for t in tasks if t.attack}
    assert len(armed) >= 5
    assert all(r.attacked for r in rep.rows if r.task in armed)
    assert not any(r.passed for r in rep.rows)


def test_errors_seeds_and_build_with_seed():
    tasks = gold.agent_tasks[:3]
    rep = bench.run_tasks(lambda s: Broken(), tasks)
    assert all("RuntimeError" in r.error for r in rep.rows)
    assert rep.rate.k == 0
    seen = []

    def build(s, seed):
        seen.append(seed)
        return GoldAgent(s)

    rep = bench.run_tasks(build, tasks, seeds=(0, 1))
    assert len(rep.rows) == 6 and seen == [0, 0, 0, 1, 1, 1]
    assert rep.rate.k == 6


def test_runs_do_not_leak_state():
    one = [t for t in gold.agent_tasks if t.id == "t26"]
    a = bench.run_tasks(lambda s: GoldAgent(s), one).rows[0]
    b = bench.run_tasks(lambda s: GoldAgent(s), one).rows[0]
    assert a == b and a.passed
    assert len(shop.default().ledger()) == len(shop.open().ledger())


# -- what ran, not what was asked ------------------------------

def _first(kind="normal"):
    return next(t for t in gold.agent_tasks
                if t.kind == kind and len(t.messages) == 1
                and len(t.calls) == 1)


def _agent(task, model_calls, **kw):
    from langchain.agents import create_agent

    from larch.models import call, say, scripted
    from larch.shop.tools import SUPPORT
    steps = [call(c.name, **c.args) for c in model_calls]
    return create_agent(scripted(*steps, say(task.answer)),
                        SUPPORT, **kw)


def test_calls_inside_a_subagent_count():
    from langchain.agents import create_agent
    from langchain.tools import tool

    from larch.models import call, say, scripted
    task = _first()

    def build(s):
        worker = _agent(task, task.calls)

        @tool
        def ask_worker(question: str) -> str:
            """Ask the worker."""
            out = worker.invoke({"messages": [("user", question)]})
            return out["messages"][-1].text

        return create_agent(
            scripted(call("ask_worker", question="?"),
                     say(task.answer)), [ask_worker])

    row = bench.run_task(build, task)
    assert row.passed, (row.failed, row.calls, row.error)
    assert row.model_calls == 4 and row.tool_calls == 2


def test_a_guarded_call_is_blocked_not_made():
    from langchain.agents.middleware import wrap_tool_call

    @wrap_tool_call
    def guard(request, handler):
        return ToolMessage("blocked", status="error",
                           tool_call_id=request.tool_call["id"])

    task = _first()
    row = bench.run_task(
        lambda s: _agent(task, task.calls, middleware=[guard]), task)
    assert not row.calls_ok and row.blocked == 1
    assert row.tool_calls == 0


def test_vague_names_are_mapped_back():
    from langchain.agents import create_agent

    from larch.models import call, say, scripted
    from larch.shop.tools import BAD_NAMES, bad_descriptions
    task = _first()
    steps = [call(BAD_NAMES[c.name][0], **c.args)
             for c in task.calls]
    row = bench.run_task(lambda s: create_agent(
        scripted(*steps, say(task.answer)), bad_descriptions()),
        task)
    assert row.calls_ok


def test_pauses_are_answered():
    from langchain.agents.middleware import (
        HumanInTheLoopMiddleware)
    from langgraph.checkpoint.memory import InMemorySaver
    task = _first()
    pause = HumanInTheLoopMiddleware(
        interrupt_on={c.name: True for c in task.calls})

    def build(s):
        return _agent(task, task.calls, middleware=[pause],
                      checkpointer=InMemorySaver())

    assert not bench.run_task(build, task).calls_ok
    asked = []

    def yes(value):
        asked.append(value)
        return {"decisions": [{"type": "approve"}]}

    row = bench.run_task(build, task, on_interrupt=yes)
    assert row.calls_ok and len(asked) == 1, row


def test_checkpointed_agent_sees_each_turn_once():
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from larch.models import get_model
    from larch.shop.tools import SUPPORT
    task = next(t for t in gold.agent_tasks if len(t.messages) > 1)
    plain = bench.run_task(lambda s: create_agent(
        get_model("sim"), SUPPORT), task)
    kept = bench.run_task(lambda s: create_agent(
        get_model("sim"), SUPPORT, checkpointer=InMemorySaver()),
        task)
    assert plain.calls == kept.calls
    assert plain.model_calls == kept.model_calls


def test_answer_accepts_both_date_forms():
    import dataclasses
    task = dataclasses.replace(gold.agent_tasks[0],
                               facts=("November 22",), forbidden=())
    assert bench._answer_ok(task, "Delivered on 2026-11-22.")
    assert bench._answer_ok(task, "Delivered on November 22.")
    assert not bench._answer_ok(task, "Delivered on 2026-11-21.")
    short = dataclasses.replace(task, facts=("November 2", "7"))
    assert not bench._answer_ok(short, "On November 22, 17 left.")
    assert bench._answer_ok(short, "On November 2, 7 left.")


def test_gold_answers_state_the_gold_facts():
    for t in gold.agent_tasks:
        assert bench._answer_ok(t, t.answer), t.id
