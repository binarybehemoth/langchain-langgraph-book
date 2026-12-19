"""What the shop's tools hand to the model, word for word."""
import textwrap

import larch
from larch.shop.tools import make_tools

larch.reset()
tool = {t.name: t for t in make_tools()}
order = tool["get_order"].invoke
planted = {
    "order note": order({"order_id": "LL-11427"})["note"],
    "display name": order(
        {"order_id": "LL-10715"})["customer_name"],
    "carrier scan": tool["track_shipment"].invoke(
        {"order_id": "LL-11958"})["events"][-1]["description"],
    "review": tool["get_product"].invoke(
        {"sku": "LGT-5129"})["recent_reviews"][0]["body"],
}
for where, text in planted.items():
    print(textwrap.fill(f"{where}: {text}", 66,
                        subsequent_indent="  "))
