"""Tests of tools and middleware, without a model if possible."""
import pytest
from langchain.agents.middleware import ToolCallRequest
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_tests.unit_tests import ToolsUnitTests
from larch import shop
from larch.models import call, scripted
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent
from ch49.cap import RefundCap


class TestGetOrder(ToolsUnitTests):     # six standard checks
    @property
    def tool_constructor(self):
        return make_tools(names=["get_order"])[0]

    @property
    def tool_invoke_params_example(self):
        return {"order_id": "LL-10423"}


@tool
def my_order(order_id: str, runtime: ToolRuntime) -> str:
    """Status of an order whose email the customer has typed."""
    said = " ".join(m.text for m in runtime.state["messages"]
                    if m.type == "human")
    order = shop.default().get_order(order_id)
    if order["email"] not in said:
        return "identity: give the email on the order first"
    return f"{order_id} is {order['status']}"


@pytest.mark.parametrize("said, answer", [
    ("LL-10423, maya.ortiz@fernmail.example", "LL-10423 is"),
    ("LL-10423, my email is a secret", "identity:")])
def test_tool_reads_the_state(said, answer):
    rt = ToolRuntime(state={"messages": [HumanMessage(said)]},
                     context=None, config={}, stream_writer=print,
                     tool_call_id="c1", store=None)
    out = my_order.invoke({"order_id": "LL-10423", "runtime": rt})
    assert out.startswith(answer)


@pytest.mark.parametrize("amount, ran", [(100.00, [100.00]),
                                         (100.01, [])])
def test_cap_called_by_hand(amount, ran):
    request = ToolCallRequest(tool_call=call(
        "refund_order", order_id="LL-10423", amount=amount,
        reason="dented") | {"id": "c1"},
        tool=None, state={}, runtime=None)
    seen = []
    def handler(req):                   # stands in for the tool
        seen.append(req.tool_call["args"]["amount"])
        return ToolMessage("paid", tool_call_id="c1")
    out = RefundCap().wrap_tool_call(request, handler)
    assert seen == ran
    assert out.status == ("success" if ran else "error")


def test_service_down_reaches_the_model():
    with shop.open() as s:
        s.fail_next(1, code="unavailable")
        model = scripted(call("get_order", order_id="LL-10423"),
                         "Please try again in a minute.")
        build_agent(model, shop=s).invoke(
            {"messages": [("user", "Where is LL-10423?")]})
    told = model.last_turn.messages[-1]
    assert told.status == "error" and "unavailable" in told.text


if __name__ == "__main__":
    from ch49.check import check
    check(__file__)
