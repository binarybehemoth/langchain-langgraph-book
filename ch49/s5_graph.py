"""Tests of the refund workflow of 36.3, without a model."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, StateUpdate
from larch import shop

from ch36.refund_flow import S3, S6, build

T = {"configurable": {"thread_id": "test"}}
MAYA = "maya.ortiz@fernmail.example"


@pytest.fixture
def desk():
    """Own shop, own saver, a new graph, and the points it ran."""
    ran = []
    with shop.open() as s:
        graph = build(s, checkpointer=InMemorySaver(),
                      hook=ran.append)
        yield s, graph, ran


@pytest.mark.parametrize("amount, decision", [
    (100.00, "auto"), (100.01, "needs_approval")])
def test_one_node(desk, amount, decision):
    _, graph, _ = desk
    update = graph.nodes["decide"].invoke({"amount": amount})
    assert update == {"decision": decision, "log": ["decide"]}


def test_start_in_the_middle(desk):
    s, graph, ran = desk
    seed = S6 | {"amount": 54.0, "email": MAYA}  # as if looked up
    graph.bulk_update_state(T, [[StateUpdate(seed, "lookup")]])
    assert graph.get_state(T).next == ("decide",)
    graph.invoke(None, T, interrupt_after=["refund"])
    assert ran == ["decide", "refund:before", "refund:after"]
    assert [r["amount"] for r in s.ledger("LL-10423")] == [54.0]
    assert s.outbox() == []                 # notify did not run


@pytest.mark.parametrize("approved, refunds", [(True, 1),
                                               (False, 0)])
def test_pause_and_answer(desk, approved, refunds):
    s, graph, ran = desk
    out = graph.invoke(S3, T)
    assert out["__interrupt__"][0].value["amount"] == 349.0
    assert graph.get_state(T).next == ("approve",)
    assert s.ledger("LL-10877") == []       # nothing before yes
    answer = {"approved": approved, "reviewer": "ST-03"}
    graph.invoke(Command(resume=answer), T)
    graph.invoke(Command(resume=answer), T)  # a second click
    assert len(s.ledger("LL-10877")) == len(s.outbox()) == refunds
    assert ran.count("lookup") == 1         # nothing ran twice


if __name__ == "__main__":
    from ch49.check import check
    check(__file__)
