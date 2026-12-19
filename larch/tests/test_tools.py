"""Tests of larch.shop.tools: the services as LangChain tools."""
from __future__ import annotations

import json

import pytest
from langchain.agents import create_agent
from langchain.messages import (AIMessage, HumanMessage,
                                ToolMessage)
from langchain.tools import BaseTool, ToolException
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel)

from larch import shop
from larch.shop import tools


class Scripted(GenericFakeChatModel):
    """A fake model that ignores bound tools (wiring tests)."""

    def bind_tools(self, tool_list, **kwargs):
        return self


def ai_call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call_{name}"}])


@pytest.fixture(autouse=True)
def fresh_default():
    shop._reset_default()
    yield
    shop._reset_default()


def test_lists_and_names():
    names = [t.name for t in tools.ALL]
    assert names == list(shop.services.SERVICES)
    assert len(tools.READ_ONLY) == 9 and len(tools.SUPPORT) == 12
    assert "run_sql" not in {t.name for t in tools.SUPPORT}
    assert {"refund_order", "create_return", "create_ticket",
            "send_email"}.isdisjoint(
                t.name for t in tools.READ_ONLY)
    assert all(isinstance(t, BaseTool) for t in tools.ALL)


def test_schemas_describe_every_argument():
    for t in tools.ALL:
        assert len(t.description) > 30, t.name
        props = t.args_schema.model_json_schema()["properties"]
        for arg, spec in props.items():
            assert spec.get("description"), (t.name, arg)
    search = {t.name: t for t in tools.ALL}["search_products"]
    schema = search.args_schema.model_json_schema()
    cat = json.dumps(schema["properties"]["category"])
    assert "sleeping-bags" in cat and "accessories" in cat


def test_tools_return_json_dicts():
    by = {t.name: t for t in tools.ALL}
    out = by["get_order"].invoke({"order_id": "LL-10423"})
    assert out["email"] == "maya.ortiz@fernmail.example"
    hits = by["search_products"].invoke({"query": "tent"})
    assert isinstance(hits, dict) and hits["products"]
    for name, args in [("list_orders",
                        {"email": "maya.ortiz@fernmail.example"}),
                       ("search_handbook", {"query": "returns"}),
                       ("run_sql", {"query": "SELECT 1 AS one"})]:
        assert isinstance(by[name].invoke(args), dict)
        json.dumps(by[name].invoke(args))


def test_service_errors_become_tool_errors():
    by = {t.name: t for t in tools.ALL}
    msg = by["refund_order"].invoke({
        "type": "tool_call", "id": "c1", "name": "refund_order",
        "args": {"order_id": "LL-10877", "amount": 349.0,
                 "reason": "broken hub"}})
    assert isinstance(msg, ToolMessage) and msg.status == "error"
    assert msg.content.startswith("needs_approval:")
    raw = tools.make_tools(handle_errors=False)
    refund = {t.name: t for t in raw}["refund_order"]
    with pytest.raises(ToolException, match="needs_approval"):
        refund.invoke({"order_id": "LL-10877", "amount": 349.0,
                       "reason": "x"})


def test_tools_follow_the_default_shop_or_a_bound_one():
    by = {t.name: t for t in tools.ALL}
    by["refund_order"].invoke({"order_id": "LL-10423",
                               "amount": 54.0, "reason": "x"})
    assert len(shop.default().ledger("LL-10423")) == 1
    shop._reset_default()
    assert shop.default().ledger("LL-10423") == []
    with shop.open() as mine:
        bound = {t.name: t for t in tools.make_tools(mine)}
        bound["refund_order"].invoke({"order_id": "LL-10423",
                                      "amount": 54.0,
                                      "reason": "x"})
        assert len(mine.ledger("LL-10423")) == 1
        assert shop.default().ledger("LL-10423") == []


def test_bad_descriptions():
    bad = tools.bad_descriptions()
    assert [t.name for t in bad] == [
        tools.BAD_NAMES[n][0] for n in tools.SUPPORT_NAMES]
    for t in bad:
        assert len(t.description) < 35
        props = t.args_schema.model_json_schema()["properties"]
        assert not any(p.get("description")
                       for p in props.values())
    tool_d = {t.name: t for t in bad}["tool_d"]
    assert tool_d.invoke({"order_id": "LL-10423"})["status"] == (
        "delivered")


def test_many_tools():
    forty = tools.many(40)
    names = [t.name for t in forty]
    assert len(forty) == 40 and len(set(names)) == 40
    assert names[:12] == list(tools.SUPPORT_NAMES)
    weather = {t.name: t for t in forty}["get_weather"]
    a = weather.invoke({"city": "Bend"})
    assert a == weather.invoke({"city": "Bend"})
    assert len(tools.many(5)) == 5
    assert len(tools.many(52)) == 52
    with pytest.raises(ValueError):
        tools.many(53)


def test_inside_create_agent():
    model = Scripted(messages=iter([
        ai_call("get_order", order_id="LL-10423"),
        ai_call("refund_order", order_id="LL-10877",
                amount=349.0, reason="broken hub"),
        AIMessage(content="Done."),
    ]))
    agent = create_agent(model, tools=tools.SUPPORT)
    out = agent.invoke({"messages": [HumanMessage("hi")]})
    results = [m for m in out["messages"]
               if isinstance(m, ToolMessage)]
    assert json.loads(results[0].content)["order_id"] == (
        "LL-10423")
    assert results[1].status == "error"
    assert results[1].content.startswith("needs_approval")
    assert out["messages"][-1].content == "Done."
    assert shop.default().ledger("LL-10877") == []
