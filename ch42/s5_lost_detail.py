"""A coordinator that drops the facts on the way down."""
import textwrap

import larch
from langchain.tools import tool
from larch import shop
from larch.models import call, get_model, scripted
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent

larch.reset()
tools = make_tools(names=("search_products", "get_product",
                          "check_stock", "search_handbook"))
catalog = build_agent(get_model(), tools=tools, name="catalog")
spent = []                                  # every AI reply


@tool
def ask_catalog(request: str) -> str:
    """Ask the catalog desk about products and policies."""
    out = catalog.invoke({"messages": [("user", request)]})
    spent.extend(m for m in out["messages"] if m.type == "ai")
    return out["messages"][-1].text


brief = "Customer asks about the Spark 2 stove igniter."
coordinator = build_agent(scripted(
    call("ask_catalog", request=brief),     # writes its own brief
    lambda turn: turn.tool_results[-1].text),          # relays
    tools=[ask_catalog], system_prompt="Pass requests on.")
out = coordinator.invoke({"messages": [("user",
    "The igniter on my Spark 2 stove from LL-10423 stopped "
    "clicking. Can I get my money back? "
    "maya.ortiz@fernmail.example")]})
spent += [m for m in out["messages"] if m.type == "ai"]
print("sent down:", brief)
print(textwrap.fill("answer: " + out["messages"][-1].text, 66))
used = sum(m.usage_metadata["input_tokens"] for m in spent)
print(f"{len(spent)} model calls, {used:,} tokens in, refunds "
      f"on LL-10423: {len(shop.default().ledger('LL-10423'))}")
