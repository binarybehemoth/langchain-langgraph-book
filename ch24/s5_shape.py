"""The shop's get_order and the lean one, as the model sees it."""
import larch
from larch import tokens
from larch.shop.tools import SUPPORT_NAMES, make_tools

from ch24.tools import lean

larch.reset()
full = next(t for t in make_tools(names=SUPPORT_NAMES)
            if t.name == "get_order")           # the shop's
call = {"name": "get_order", "args": {"order_id": "LL-10423"},
        "id": "call-1", "type": "tool_call"}
for t in (full, lean(full)):
    msg = t.invoke(call)                         # a ToolMessage
    print(f"{tokens.count_message(msg):4} tokens to the model;",
          "artifact:", type(msg.artifact).__name__)
