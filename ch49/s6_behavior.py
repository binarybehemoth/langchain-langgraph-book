"""Behavior, not wording: twenty runs of S2 over HTTP (tests)."""
from math import comb

import larch
import pytest
from agentevals.trajectory.match import (
    create_trajectory_match_evaluator)
from langchain.messages import AIMessage
from langchain_openai import ChatOpenAI
from larch import shop, wire

from ch21.support_agent import build_agent

S2 = {"messages": [("user", "My stove arrived dented. Order "
                    "LL-10423, maya.ortiz@fernmail.example. "
                    "Please refund USD 54.00.")]}


def gold(name, **args):              # one step of the gold path
    return AIMessage("", tool_calls=[
        {"name": name, "args": args, "id": name}])


GOLD = [gold("get_order", order_id="LL-10423"),
        gold("refund_order", order_id="LL-10423", amount=54.0)]
path_ok = create_trajectory_match_evaluator(
    trajectory_match_mode="superset",   # gold calls, others too
    tool_args_match_mode="superset")    # gold args, others too
N, NEED = 20, 17                        # the rule: 17 of 20


def chance(p, n=N, need=NEED):
    """How often an agent right with probability p passes."""
    return sum(comb(n, k) * p**k * (1 - p)**(n - k)
               for k in range(need, n + 1))


def test_the_rule_separates_good_from_bad():
    assert chance(0.95) > 0.98 and chance(0.70) < 0.11


@pytest.mark.integration
def test_s2_refunds_once():
    texts, effects, paths = set(), 0, 0
    with wire.serve(port=21491) as srv:  # a provider's address
        for seed in range(N):
            larch.reset()                # a fresh default shop
            model = ChatOpenAI(model="larch-sim-1", seed=seed,
                               base_url=srv.base_url,
                               api_key="test-key-made-up-here")
            out = build_agent(model).invoke(S2)
            texts.add(out["messages"][-1].text)
            paid = shop.default().ledger("LL-10423")
            effects += [r["amount"] for r in paid] == [54.0]
            paths += path_ok(outputs=out["messages"],
                             reference_outputs=GOLD)["score"]
    print(f"{len(texts)} wordings, {effects} right effects,"
          f" {paths} right paths in {N} runs")
    assert effects >= NEED and paths >= NEED


if __name__ == "__main__":
    from ch49.check import check
    check(__file__, "-s", "-m", "integration")
