"""One refund test with a fake and with the scripted model."""
import pytest
from langchain.messages import AIMessage
from larch import shop
from larch.models import call, scripted

from ch21.support_agent import PROMPT, build_agent
from ch49.cap import RefundCap
from ch49.s3_fakes import ToolFake

S2 = {"messages": [("user", "My stove arrived dented. LL-10423, "
                    "maya.ortiz@fernmail.example. Refund it.")]}
ARGS = {"order_id": "LL-10423", "reason": "dented"}
NEW_TICKETS = ("SELECT 1 FROM tickets WHERE created_at > "
               "'2026-12-01T09'")              # made in the test


@pytest.fixture
def s():                                # a private shop per test
    with shop.open() as s:              # deleted afterwards
        yield s


def test_refund_with_a_fake(s):
    fake = ToolFake(messages=iter([AIMessage("", tool_calls=[{
        "name": "refund_order", "args": ARGS | {"amount": 54.0},
        "id": "c1"}]), "Refunded USD 54.00."]))
    build_agent(fake, shop=s).invoke(S2)
    assert [r["amount"] for r in s.ledger("LL-10423")] == [54.0]


def test_refund_with_the_scripted_model(s):
    model = scripted(call("refund_order", **ARGS, amount=54.0),
                     "Refunded USD 54.00.")
    build_agent(model, shop=s).invoke(S2)
    assert [r["amount"] for r in s.ledger("LL-10423")] == [54.0]
    sent = model.last_turn                 # the second request
    assert sent.system == PROMPT and len(sent.tool_names) == 12
    assert sent.messages[-1].type == "tool"
    assert '"amount": 54.0' in sent.messages[-1].text


def ticket_if_refused(turn):            # a rule: reads the result
    if turn.tool_results[-1].status == "error":
        return call("create_ticket", subject="Refund approval",
                    email="maya.ortiz@fernmail.example",
                    body=turn.tool_results[-1].text)
    return "Refunded."


@pytest.mark.parametrize("amount, refunds, tickets",
                         [(100.00, 1, 0), (100.01, 0, 1)])
def test_one_rule_two_paths(s, amount, refunds, tickets):
    model = scripted(call("refund_order", **ARGS, amount=amount),
                     ticket_if_refused, "A supervisor decides.")
    agent = build_agent(model, shop=s, middleware=[RefundCap()])
    agent.invoke(S2)
    assert len(s.ledger("LL-10423")) == refunds
    assert len(s.query(NEW_TICKETS)) == tickets


if __name__ == "__main__":
    from ch49.check import check
    check(__file__)
