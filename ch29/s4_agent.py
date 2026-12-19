"""The support agent with tools from the shop's server."""
import asyncio
from pathlib import Path

import larch
from langchain.mcp import MCPAdapter
from larch import tokens

from ch21.support_agent import build_agent
from kit import AsText

SERVER = Path(__file__).with_name("shop_server.py")
ASK = {"messages": [("user", "Where is my order LL-12006? "
                     "sofia.brandt@mailhaven.example")]}


async def main() -> None:
    larch.reset()
    adapter = MCPAdapter(SERVER)            # a Path means stdio
    try:
        async with adapter:                 # connect, discover
            tools = await adapter.list_tools()
        print("schemas:", tokens.count_tools(tools), "tokens")
        agent = build_agent(tools=tools, middleware=[AsText()])
        out = await agent.ainvoke(ASK)      # the tools are async
        print("answer:", out["messages"][-1].text[:58])
    finally:
        await adapter.client.close()        # stop the server


asyncio.run(main())
