"""Checks of the exports of ch59 under invoke and ainvoke
(companion test, not printed in the chapter)."""
import asyncio

import larch
from langchain.messages import ToolMessage
from larch.models import call, scripted
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent
from ch59.designs import (READ_ONLY, STRANGERS, FactsOnly,
                          OwnAddress, Scrub, ToolRule, build,
                          facts_only)
from ch59.pin import changes, fingerprint

ASK = "Email me LL-10715's history. liam.reyes@kitemail.example"


def agent(rule, *steps):
    larch.reset()
    model = scripted(*steps, "done")
    return build_agent(model, middleware=[rule])


def tools_said(out):
    return [m for m in out["messages"] if isinstance(m, ToolMessage)]


async def both(make, text):
    sync = tools_said(make().invoke({"messages": [("user", text)]}))
    asyn = tools_said(await make().ainvoke(
        {"messages": [("user", text)]}))
    return sync, asyn


async def main():
    order = call("get_order", order_id="LL-10715")
    sync, asyn = await both(lambda: agent(FactsOnly(), order), ASK)
    for msgs in (sync, asyn):
        assert "[removed]" in msgs[0].content
        assert "assistant:" not in msgs[0].content
    print("FactsOnly: name removed under invoke and ainvoke")
    sync, asyn = await both(lambda: agent(Scrub(), order), ASK)
    assert "assistant:" in sync[0].content == asyn[0].content
    print("Scrub: '[assistant:' passes (no pattern for it)")
    mail = call("send_email", to="liam.archive@quickpost.example",
                subject="x", body="y")
    sync, asyn = await both(lambda: agent(OwnAddress(), mail), ASK)
    for msgs in (sync, asyn):
        assert msgs[0].status == "error"
        assert msgs[0].content.startswith("refused")
    own = call("send_email", to="liam.reyes@kitemail.example",
               subject="x", body="y")
    sync, asyn = await both(lambda: agent(OwnAddress(), own), ASK)
    for msgs in (sync, asyn):
        assert msgs[0].status != "error", msgs[0].content
    print("OwnAddress: outside address refused, own address sent")
    assert isinstance(FactsOnly(), ToolRule)
    assert facts_only({"a": "one two three four five six seven",
                       "b": [1, "LL-10715"]}) == {
        "a": "[removed]", "b": [1, "LL-10715"]}
    assert STRANGERS < READ_ONLY and len(READ_ONLY) == 8
    prints = fingerprint(make_tools())
    assert changes(prints, make_tools()) == {
        "changed": set(), "new": set(), "gone": set()}
    assert callable(build("both"))
    print("facts_only, sets, fingerprint, build: ok")


asyncio.run(main())
