"""A server that wants a bearer token; a tool that reads it."""
import asyncio

import httpx
import larch
from fastmcp import Client, FastMCP
from fastmcp.server.auth import (AccessToken, RemoteAuthProvider,
                                 TokenVerifier)
from fastmcp.server.dependencies import TokenClaim
from langchain.mcp import MCPAdapter
from larch import shop

from web import serving

BASE = "http://127.0.0.1:21292"
META = BASE + "/.well-known/oauth-protected-resource/mcp"
LOGIN = "https://login.larch-lantern.example"   # never contacted
ISSUED = {"tok-7f3a": "maya.ortiz@fernmail.example"}  # at login


class ShopTokens(TokenVerifier):       # checks bearer tokens
    async def verify_token(self, token: str):
        email = ISSUED.get(token)
        if email is None:
            return None                     # the server sends 401
        return AccessToken(token=token, client_id="chat-window",
                           scopes=["orders:read"],
                           claims={"email": email})


server = FastMCP("lantern-account", auth=RemoteAuthProvider(
    ShopTokens(), base_url=BASE, authorization_servers=[LOGIN]))


@server.tool
def my_orders(email: str = TokenClaim("email")) -> list[str]:
    """The signed-in customer's latest orders."""
    return [o["order_id"] for o in shop.list_orders(email)]


async def main() -> None:
    larch.reset()
    async with (serving(server, 21292) as url,
                httpx.AsyncClient() as http):
        r = await http.post(url, json={})       # no token
        how = r.headers["www-authenticate"]     # where to sign in
        print(r.status_code, how.replace(META, "META"))
        adapter = MCPAdapter(Client(url, auth="tok-7f3a"))
        async with adapter:
            tool = (await adapter.list_tools())[0]
        print(tool.name, "- the model fills in:", tool.args)
        msg = await tool.ainvoke({"type": "tool_call", "id": "c1",
                                  "name": tool.name, "args": {}})
        print(msg.text)


asyncio.run(main())
