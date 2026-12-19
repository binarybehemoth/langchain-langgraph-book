"""The shop's read-only services as an MCP server."""
from fastmcp import FastMCP
from larch.shop import handbook
from larch.shop.tools import make_tools

server = FastMCP("lantern-shop", version="1.0")
for t in make_tools(names=("get_order", "track_shipment",
                           "search_handbook")):
    server.tool(t.func, name=t.name, description=t.description,
                annotations={"readOnlyHint": True})


@server.resource("handbook://{doc_id}")
def handbook_page(doc_id: str) -> str:
    """One page of the shop's handbook, as text."""
    return handbook.get(doc_id).text


@server.prompt
def late_parcel(order_id: str, email: str) -> str:
    """Ask about a parcel that has not arrived."""
    return f"Where is my order {order_id}? {email}"


if __name__ == "__main__":                  # started as a program
    server.run(show_banner=False)           # stdio
