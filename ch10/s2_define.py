"""A tool from a typed, documented function."""
import json
import textwrap

from langchain.tools import tool
from langchain_core.utils.function_calling import (
    convert_to_openai_tool)
from larch import shop


@tool(parse_docstring=True)
def get_order(order_id: str) -> dict:
    """Look up one order: items, status, totals and dates.

    Args:
        order_id: Order id such as LL-10423.
    """
    return shop.get_order(order_id)


print(type(get_order).__name__, "|", get_order.name)
print(get_order.description)
wire = json.dumps(convert_to_openai_tool(get_order))
print(textwrap.fill(wire, 66))
