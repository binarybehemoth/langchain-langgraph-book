"""The support agent offered as one MCP tool."""
import asyncio
import secrets

import larch
from fastmcp import FastMCP
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.memory import InMemorySaver

from ch21.support_agent import build_agent

desk = FastMCP("lantern-assistant")
support = build_agent(checkpointer=InMemorySaver())  # simulated


@desk.tool
async def ask_support(question: str, conversation_id: str) -> str:
    """Ask the shop's support desk; reuse conversation_id."""
    out = await support.ainvoke(        # the thread remembers
        {"messages": [("user", question)]},
        {"configurable": {"thread_id": conversation_id}})
    return out["messages"][-1].text


async def main() -> None:
    larch.reset()
    async with MCPAdapter(desk) as adapter:     # a partner's view
        ask_desk = (await adapter.list_tools())[0]
    cid = secrets.token_urlsafe(16)             # unguessable
    for question in ("Where is my order LL-12006? "
                     "sofia.brandt@mailhaven.example",
                     "Which order did I ask about?"):
        blocks = await ask_desk.ainvoke(
            {"question": question, "conversation_id": cid})
        print("desk:", blocks[0]["text"][:58])


asyncio.run(main())
