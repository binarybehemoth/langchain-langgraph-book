"""What the fake chat models of langchain-core do (tests)."""
import pytest
from langchain.agents import create_agent
from langchain.messages import AIMessage
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel, GenericFakeChatModel)
from larch.shop.tools import make_tools

TOOLS = make_tools(names=["get_order"])     # reads only
ASK = {"messages": [("user", "Did LL-10423 arrive?")]}
LOOKUP = {"name": "get_order", "args": {"order_id": "LL-10423"},
          "id": "c1"}
CALL = AIMessage("", tool_calls=[LOOKUP])   # a reply to replay


def test_list_model_repeats_and_streams_letters():
    m = FakeListChatModel(responses=["Delivered.", "Refunded."])
    assert [m.invoke("?").text for _ in range(3)] == [
        "Delivered.", "Refunded.", "Delivered."]
    assert [c.text for c in m.stream("?")][:3] == ["R", "e", "f"]


def test_generic_model_streams_words_then_runs_out():
    m = GenericFakeChatModel(messages=iter(["Ships today."]))
    assert [c.text for c in m.stream("?")] == [
        "Ships", " ", "today."]
    with pytest.raises(StopIteration):
        m.invoke("?")


def test_no_fake_binds_tools():
    fake = GenericFakeChatModel(messages=iter([CALL]))
    with pytest.raises(NotImplementedError):
        create_agent(fake, TOOLS).invoke(ASK)


class ToolFake(GenericFakeChatModel):   # the documented repair
    def bind_tools(self, tools, **kwargs):
        return self                     # the tools are ignored


def test_repaired_fake_runs_the_loop():
    fake = ToolFake(messages=iter([CALL, "It was delivered."]))
    out = create_agent(fake, TOOLS).invoke(ASK)
    assert [m.type for m in out["messages"]] == [
        "human", "ai", "tool", "ai"]
    assert '"status": "delivered"' in out["messages"][2].text


if __name__ == "__main__":
    from ch49.check import check
    check(__file__)
