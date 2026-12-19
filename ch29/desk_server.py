"""The back office: one tool with a side effect (stdio)."""
from fastmcp import FastMCP
from larch import shop

server = FastMCP("lantern-desk", version="1.0")


@server.tool
def refund_order(order_id: str, amount: float, reason: str):
    """Refund an amount of an order to the card that paid it."""
    return shop.refund_order(order_id, amount, reason)


if __name__ == "__main__":
    server.run(show_banner=False)
