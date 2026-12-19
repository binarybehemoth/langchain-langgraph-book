"""Content for the model, an artifact for your code."""
import larch
from langchain.agents import create_agent
from langchain.tools import tool
from larch import shop
from larch.models import call, scripted

larch.reset()


@tool(response_format="content_and_artifact")
def search_products(query: str) -> tuple[str, list[dict]]:
    """Search the catalog. Returns a one-line summary."""
    rows = shop.search_products(query, limit=5)
    ok = [r["sku"] for r in rows if r["in_stock"]]
    return f"{len(rows)} found; in stock: {', '.join(ok)}", rows


model = scripted(call("search_products", query="two person tent"),
                 "Four of them are in stock.")
out = create_agent(model, [search_products]).invoke(
    {"messages": [("user", "Do you have a 2-person tent?")]})
message = out["messages"][2]
print("content:", message.content)
rows = message.artifact
print(f"artifact: {len(rows)} rows:", ", ".join(rows[0]))
