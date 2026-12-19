"""Tool errors in an agent: what the model sees, what stops."""
from textwrap import shorten

import larch
from langchain.agents import create_agent
from langchain.tools import ToolException
from larch import shop
from larch.models import call, scripted
from larch.shop.tools import make_tools

ASK = {"messages": [("user", "LL-10877: pole hub cracked, "
                     "footprint torn. Refund both.")]}
REFUND = dict(order_id="LL-10877", reason="tent and footprint")
FOUR = [call("refund_order", amount=349.0, **REFUND),   # too big
        call("refund_order", amount=45.0, **REFUND),    # fine
        call("refund_order", amount="the footprint", **REFUND),
        call("cancel_shipment", order_id="LL-10877")]   # no such

for handle in (True, False):
    larch.reset()
    model = scripted(FOUR, "The footprint is refunded; the tent "
                           "needs a supervisor's approval.")
    agent = create_agent(model, make_tools(handle_errors=handle))
    print(f"handle_errors={handle}")
    try:
        for m in agent.invoke(ASK)["messages"][2:6]:
            text = m.content.split("with error:")[-1]
            print(f"  {m.status:7}", shorten(text, 56))
    except ToolException as e:
        print("  raised ToolException:", shorten(str(e), 40))
    refunds = shop.default().ledger(order_id="LL-10877")
    print("  model calls:", model.calls, "| refunds made:",
          [r["amount"] for r in refunds])
