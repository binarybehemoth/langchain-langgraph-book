"""Test a server in process: tools, a resource, a prompt."""
import asyncio

import larch
from fastmcp import Client

from shop_server import server


async def main() -> None:
    larch.reset()
    async with Client(server) as client:    # no process, no port
        for t in await client.list_tools():
            print(f"tool {t.name:16}",
                  list(t.input_schema["properties"]),
                  "read-only:", t.annotations.read_only_hint)
        page = await client.read_resource("handbook://hb-001")
        print("resource:", page[0].text.splitlines()[0])
        p = await client.get_prompt("late_parcel", {
            "order_id": "LL-12006",
            "email": "sofia.brandt@mailhaven.example"})
        print("prompt:", p.messages[0].role,
              repr(p.messages[0].content.text[:40]))
        r = await client.call_tool("get_order", {
            "order_id": "LL-00000"}, raise_on_error=False)
        print("error:", r.is_error, r.content[0].text)


asyncio.run(main())
