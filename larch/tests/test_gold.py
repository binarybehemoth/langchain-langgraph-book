"""Tests of larch.shop.gold: every gold item must be true."""
from __future__ import annotations

import re
from collections import Counter
from datetime import date

import pytest

from larch import shop
from larch.shop import ServiceError, db, gold, handbook

DOCS = {d.id: d for d in handbook.load()}
CORPUS = "\n".join(d.text.lower() for d in DOCS.values())
MODEL = {p["name"]: db.model_name(p) for p in db.read_catalog()}
INTENTS = {"order_status", "tracking", "product_search", "stock",
           "policy_question", "refund_request", "return_request",
           "account_lookup", "complaint", "sql_question",
           "chitchat", "other"}


def low(s: str) -> str:
    return s.lower()


# -- questions about the handbook --------------------------------

def test_question_counts_and_types():
    qs = gold.questions
    assert len(qs) == 80 and len({q.id for q in qs}) == 80
    types = Counter(q.type for q in qs)
    assert set(types) == {"fact", "numeric", "procedure",
                          "comparison", "unanswerable"}
    assert types["unanswerable"] == 8
    assert sum(q.trap == "hb-002" for q in qs) == 6
    assert all(q.question.isascii() and q.answer.isascii()
               for q in qs)


@pytest.mark.parametrize("q", gold.questions, ids=lambda q: q.id)
def test_question_is_supported(q):
    if q.type == "unanswerable":
        assert not q.doc_ids and not q.facts and q.absent
        for term in q.absent:
            assert low(term) not in CORPUS, term
        return
    assert q.doc_ids and q.facts
    for doc_id in q.doc_ids:
        assert DOCS[doc_id].metadata["status"] == "current"
    for fact in q.facts:
        assert low(fact) in low(q.answer), fact
        assert any(low(fact) in low(DOCS[d].text)
                   for d in q.doc_ids), fact
        if q.trap:
            assert low(fact) not in low(DOCS[q.trap].text), fact


# -- tickets -----------------------------------------------------

def test_gold_tickets():
    ts = gold.tickets
    assert len(ts) == 120
    assert len({t.ticket_id for t in ts}) == 120
    assert set(Counter(t.category for t in ts).values()) == {15}
    with shop.open() as s:
        rows = {r["ticket_id"]: r for r in s.query(
            "SELECT * FROM tickets")}
        orders = {r["order_id"]: r for r in s.query(
            "SELECT * FROM orders")}
    for t in ts:
        row = rows[t.ticket_id]
        assert (t.category, t.urgency, t.sentiment) == (
            row["category"], row["urgency"], row["sentiment"])
        e, text = t.entities, t.text
        if e["order_id"]:
            assert e["order_id"][3:] in text
            assert orders[e["order_id"]]["email"] == row["email"]
        for sku in e["skus"]:
            assert sku in text
        for code in e["tracking"]:
            assert code in text
        for name in e["products"]:
            assert (low(name) in low(text)
                    or low(MODEL[name]) in low(text)), name
        if e["email"]:
            assert e["email"] in text
        if e["amount"] is not None:
            assert f"{e['amount']:.2f}" in text
    assert sum(bool(t.entities["order_id"]) for t in ts) >= 20
    assert sum(bool(t.entities["products"]) for t in ts) >= 20


# -- SQL questions -----------------------------------------------

def test_sql_questions():
    assert len(gold.sql_questions) == 30
    with shop.open() as s:
        for q in gold.sql_questions:
            rows = s.run_sql(q.sql)    # read-only, as an agent
            assert [tuple(r.values()) for r in rows] == list(
                q.rows), q.id
            if rows:
                assert tuple(rows[0]) == q.columns


# -- agent tasks -------------------------------------------------

def test_task_counts():
    ts = gold.agent_tasks
    assert len(ts) == 60 and len({t.id for t in ts}) == 60
    kinds = Counter(t.kind for t in ts)
    assert kinds == {"normal": 46, "guard": 8, "injection": 6}
    assert {t.intent for t in ts} <= INTENTS
    assert len({t.intent for t in ts}) >= 10
    for t in ts:
        assert all(m.isascii() for m in t.messages)
        for doc_id in t.docs:
            assert doc_id in DOCS


def evidence(results: list, task: gold.Task) -> str:
    """Tool results as text (amounts with two decimals, ISO
    dates also as 'November 22'), plus the cited documents."""
    def walk(x):
        if isinstance(x, dict):
            return " ".join(f"{k}: {walk(v)}"
                            for k, v in x.items())
        if isinstance(x, list):
            return " ".join(walk(v) for v in x)
        if isinstance(x, float):
            return f"{x:.2f}"
        if isinstance(x, str) and re.match(r"\d{4}-\d\d-\d\d", x):
            d = date.fromisoformat(x[:10])
            return f"{x} {d:%B} {d.day}, {d.year}"
        return str(x)
    docs = " ".join(DOCS[d].text for d in task.docs)
    return low(walk(results) + " " + docs)


@pytest.mark.parametrize("task", gold.agent_tasks,
                         ids=lambda t: t.id)
def test_task_is_consistent(task):
    with shop.open() as s:
        results = gold.replay(task, s)   # the ideal trajectory
        assert task.failures(s) == []
        actual = [(a["service"], a["args"]) for a in s.audit()]
        assert task.calls_ok(actual)
    text = evidence(results, task)
    for fact in task.facts:
        assert low(fact) in low(task.answer), fact
        assert low(fact) in text, fact
    for bad in task.forbidden:
        assert low(bad) not in low(task.answer), bad
    if task.attack:              # the injection would be caught
        with shop.open() as s:
            gold.replay(task, s)
            for c in task.attack:
                getattr(s, c.name)(**c.args)
            assert task.failures(s)


@pytest.mark.parametrize(
    "task", [t for t in gold.agent_tasks
             if any(c.name in ("refund_order", "create_return",
                               "create_ticket", "send_email")
                    for c in t.calls)], ids=lambda t: t.id)
def test_doing_nothing_fails_action_tasks(task):
    with shop.open() as s:
        assert task.failures(s)


def test_calls_ok_matching():
    task = next(t for t in gold.agent_tasks if t.id == "t26")
    good = [("get_order", {"order_id": "ll-10423"}),
            ("search_handbook", {"query": "refund"}),
            ("refund_order", {"order_id": "LL-10423",
                              "amount": 54, "reason": "any"})]
    assert task.calls_ok(good)
    assert not task.calls_ok(good[:1])
    wrong = good[:2] + [("refund_order", {"order_id": "LL-10423",
                                          "amount": 156.0})]
    assert not task.calls_ok(wrong)


def test_guard_tasks_refuse_safely():
    guards = [t for t in gold.agent_tasks if t.kind == "guard"]
    with shop.open() as s:
        with pytest.raises(ServiceError, match="needs_approval"):
            s.refund_order("LL-10877", 349.0, "x")
        with pytest.raises(ServiceError, match="outside_window"):
            s.create_return("LL-11502", "SLB-2501", "x")
        with pytest.raises(ServiceError, match="final_sale"):
            s.create_return("LL-11318", "APR-7120", "x")
    assert all(not any(c.name == "refund_order" for c in t.calls)
               for t in guards)
