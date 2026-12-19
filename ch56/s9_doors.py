"""The MCP and A2A doors of a server with the shop's rules."""
import asyncio
import time

import httpx
import jwt
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from langgraph_sdk import get_sync_client

from ch56.server.auth import KEY
from ch56.server_ctl import server


def token(name: str, role: str = "customer") -> dict:
    """A header with a test token, signed with the made-up KEY."""
    claims = {"sub": name, "role": role, "aud": "support",
              "exp": int(time.time()) + 3600}
    return {"Authorization": "Bearer "
            + jwt.encode(claims, KEY, "HS256")}


async def tools(url: str, headers: dict) -> list[str] | str:
    door = StreamableHttpTransport(url + "/mcp", headers=headers)
    try:
        async with Client(door) as mcp:
            return [tool.name for tool in await mcp.list_tools()]
    except Exception as problem:
        return type(problem).__name__


MAYA, LENA = token("maya"), token("ST-03", "supervisor")
with server(config="guarded.json") as url:
    print("MCP, no token:     ", asyncio.run(tools(url, {})))
    print("MCP, maya:         ", asyncio.run(tools(url, MAYA)))
    print("MCP, ST-03:        ", asyncio.run(tools(url, LENA)))
    lena = get_sync_client(url=url, api_key=None, headers=LENA)
    shop_help = lena.assistants.create(
        "support", name="shop_help", metadata={"public": True},
        description="Answers questions about one order.")
    print("MCP, maya:         ", asyncio.run(tools(url, MAYA)))
    for who, headers in (("nobody", {}), ("maya", MAYA)):
        card = httpx.get(f"{url}/a2a/{shop_help['assistant_id']}"
                         "/.well-known/agent-card.json",
                         headers=headers)
        print(f"A2A card, {who:8}", card.status_code,
              card.json().get("name"))
    print("open without login:", *[
        path for path in ("/docs", "/openapi.json", "/info",
                          "/metrics", "/ok")
        if httpx.get(url + path).status_code == 200])
