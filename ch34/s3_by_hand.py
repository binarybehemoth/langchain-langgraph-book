"""A tool node written by hand, and four calls to try it on."""
from concurrent.futures import ThreadPoolExecutor

import larch
from langchain.messages import AIMessage, ToolMessage
from larch.models import call
from larch.shop.tools import SUPPORT_NAMES, make_tools

larch.reset()
TOOLS = {t.name: t for t in make_tools(names=SUPPORT_NAMES)}

def run_one(tc: dict) -> ToolMessage:     # tc: one tool call
    tool = TOOLS.get(tc["name"])
    try:
        if tool is None:
            raise LookupError(f"no tool named {tc['name']}")
        return tool.invoke(tc)            # a ToolMessage back
    except Exception as e:                # the model hears why
        return ToolMessage(f"Error: {e}", tool_call_id=tc["id"],
                           name=tc["name"], status="error")

def tool_node(state) -> dict:
    calls = state["messages"][-1].tool_calls
    with ThreadPoolExecutor() as pool:    # side by side
        return {"messages": list(pool.map(run_one, calls))}

FOUR = [call("get_order", order_id="LL-10423"),
        call("refund_order", order_id="LL-10877", amount=349.0,
             reason="Pole hub cracked"),  # needs a supervisor
        call("get_order", order="LL-10423"),        # bad argument
        call("cancel_order", order_id="LL-11873")]  # no such tool
