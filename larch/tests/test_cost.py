"""Tests of larch.cost: prices, costs and the Budget guard."""

from __future__ import annotations

import pytest
from langchain.agents import create_agent
from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.globals import set_llm_cache
from langchain_core.messages import AIMessage

import larch
from larch.cost import (
    NOTES,
    PRICES,
    Budget,
    BudgetExceeded,
    cost,
    cost_by_model,
    price,
)
from larch.models import scripted
from larch.sim import shop_model


@pytest.fixture(autouse=True)
def fresh_world():
    larch.reset()
    yield
    set_llm_cache(None)


def test_price_table_matches_the_research_notes():
    expected = {
        "gpt-6.3-astra": (8.00, 40.00),
        "gpt-6.2-sol": (2.00, 10.00),
        "gpt-6.1-terra": (1.00, 5.00),
        "gpt-6-luna": (0.10, 0.50),
        "claude-fable-5-2": (8.00, 40.00),
        "claude-opus-5-5": (4.00, 20.00),
        "claude-sonnet-5-5": (2.00, 10.00),
        "claude-haiku-5-5": (0.10, 0.50),
        "gemini-4-carbon": (4.00, 20.00),
        "gemini-4-neon": (3.00, 15.00),
        "gemini-4-hydrogen": (1.50, 7.50),
        "gemini-3.8-flash": (0.75, 3.75),
        "gemini-3.5-flash-lite": (0.30, 2.50),
        "grok-4.7": (2.00, 6.00),
        "grok-4.3": (1.25, 2.50),
        "deepseek-v4-pro": (1.32, 3.96),
        "deepseek-flash": (0.30, 1.20),
        "larch-sim-1": (0.50, 1.50),
    }
    for model, (p_in, p_out) in expected.items():
        assert PRICES[model][:2] == (p_in, p_out), model
    assert all(p[2] == "2026-12-15" for p in PRICES.values())
    assert set(NOTES) <= set(PRICES)


def test_price_lookup_accepts_providers_and_dated_ids():
    assert price("openai:gpt-6-luna") == (0.10, 0.50)
    assert price("gpt-6-luna-2026-11-02") == (0.10, 0.50)
    assert price("anthropic:claude-opus-5-5") == (4.00, 20.00)
    with pytest.raises(KeyError, match="no price"):
        price("mystery-model")


def test_cost_of_usage_dicts_and_messages():
    usage = {"input_tokens": 1_000_000, "output_tokens": 500_000,
             "total_tokens": 1_500_000}
    assert cost(usage, "gpt-6.2-sol") == pytest.approx(7.0)
    msg = AIMessage("hi", usage_metadata=usage)
    assert cost(msg, "larch-sim-1") == pytest.approx(1.25)
    model = scripted("one two three")
    with get_usage_metadata_callback() as cb:
        model.invoke("hello")
    total = cost_by_model(cb.usage_metadata)
    u = cb.usage_metadata["larch-sim-1"]
    assert total == pytest.approx(
        (u["input_tokens"] * 0.5 + u["output_tokens"] * 1.5)
        / 1e6)


def test_budget_adds_up_and_reports():
    budget = Budget(max_usd=1.0)
    model = scripted("a", "b c", "d e f")
    msgs = [model.invoke(q, config={"callbacks": [budget]})
            for q in ("one", "two", "three")]
    assert budget.calls == 3
    assert budget.input_tokens == sum(
        m.usage_metadata["input_tokens"] for m in msgs)
    assert budget.usd == pytest.approx(sum(
        cost(m, "larch-sim-1") for m in msgs))
    report = budget.report()
    assert "larch-sim-1" in report and "total" in report
    assert all(len(line) <= 66 for line in report.splitlines())


def test_budget_stops_a_run_at_the_cap():
    budget = Budget(max_tokens=30)  # one call uses 35
    model = scripted("word " * 30, loop=True)
    with pytest.raises(BudgetExceeded, match="30-token"):
        model.invoke("hi", config={"callbacks": [budget]})
    with pytest.raises(BudgetExceeded, match="already spent"):
        model.invoke("again", config={"callbacks": [budget]})
    assert budget.calls == 1


def test_budget_stops_an_agent():
    budget = Budget(max_usd=0.0002)
    agent = create_agent(shop_model(), [])
    with pytest.raises(BudgetExceeded):
        for _ in range(50):
            agent.invoke({"messages": [("user", "hello " * 40)]},
                         config={"callbacks": [budget]})
    assert budget.usd > 0.0002
    assert budget.calls >= 2


def test_cache_hits_are_free_and_unknown_models_flagged():
    set_llm_cache(InMemoryCache())
    budget = Budget()
    model = scripted("cached answer")
    model.invoke("q", config={"callbacks": [budget]})
    first = budget.usd
    model.invoke("q", config={"callbacks": [budget]})
    assert budget.calls == 2 and budget.usd == first
    odd = scripted("x", loop=True, model_name="mystery-model")
    odd.invoke("q", config={"callbacks": [budget]})
    assert "no price for: mystery-model" in budget.report()
    own = Budget(prices={"mystery-model": (1.0, 1.0)})
    odd.invoke("other", config={"callbacks": [own]})
    assert own.usd > 0
