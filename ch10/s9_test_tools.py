"""Tests for tools without a model (pytest runs them as well)."""
import larch
import pytest
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from larch.shop.tools import make_tools
from pydantic import ValidationError

larch.reset()
T = {t.name: t for t in make_tools()}
REFUND = {"order_id": "LL-10877", "amount": 349.0, "reason": "x"}


@tool
def my_email(runtime: ToolRuntime[dict]) -> str:
    """The signed-in customer's email address."""
    return runtime.context["email"]


def test_bad_argument_raises():
    with pytest.raises(ValidationError):
        T["refund_order"].invoke({**REFUND, "amount": "all"})


def test_refusal_becomes_error_message():
    call = {"type": "tool_call", "id": "t1",
            "name": "refund_order", "args": REFUND}
    msg = T["refund_order"].invoke(call)
    assert isinstance(msg, ToolMessage) and msg.status == "error"


def test_runtime_by_hand():
    ctx = {"email": "maya.ortiz@fernmail.example"}
    rt = ToolRuntime(state={"messages": []}, context=ctx,
                     config={}, stream_writer=print,
                     tool_call_id="t2", store=None)
    assert my_email.invoke({"runtime": rt}).startswith("maya.")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
