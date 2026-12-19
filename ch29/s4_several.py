"""A second server renames the first one's tools."""
import asyncio
import sys
from pathlib import Path

from fastmcp.client.group import ClientGroup
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.memory import InMemorySaver
from larch.models import call, scripted

from ch21.support_agent import build_agent
from kit import stop
from shop_server import server
from web import serving

HERE = Path(__file__).parent
ASK = {"messages": [("user", "Refund my stove, LL-10423.")]}
CFG = {"configurable": {"thread_id": "t"}}
REFUND = {"order_id": "LL-10423", "amount": 54.0, "reason": "dud"}
DESK = {"command": sys.executable,          # a stdio server
        "args": [str(HERE / "desk_server.py")]}


async def refund_through(target, gates: dict) -> None:
    adapter = MCPAdapter(target)
    try:
        async with adapter:
            tools = await adapter.list_tools()
        names = {t.name for t in tools}
        refund = next(n for n in names if "refund_order" in n)
        model = scripted(call(refund, **REFUND), "Done.")
        agent = build_agent(model, tools=tools,
                            checkpointer=InMemorySaver(),
                            middleware=[
                                HumanInTheLoopMiddleware(gates)])
        out = await agent.ainvoke(ASK, CFG, version="v2")
        ran = out.value["messages"][-2].text[:23]   # the result
        print(f"{refund:18}", "paused" if out.interrupts else ran,
              "| gates found:", set(gates) <= names)
    finally:
        await stop(adapter)                 # end the children


async def main() -> None:
    gate = {"refund_order": True}           # a person decides
    await refund_through({"mcpServers": {"desk": DESK}}, gate)
    async with serving(server, 21290) as url:   # shop over HTTP
        both = {"desk": DESK, "shop": {"url": url}}
        await refund_through({"mcpServers": both}, gate)
    group = ClientGroup.from_config(        # prefixes even one
        {"mcpServers": {"desk": DESK}})
    await refund_through(group, {"desk_refund_order": True})


asyncio.run(main())
