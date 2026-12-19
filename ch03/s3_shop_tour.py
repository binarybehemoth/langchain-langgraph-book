"""A tour of the shop: an order, the handbook, the ledger."""
import larch
from larch import shop

larch.reset()
s = shop.open()                    # a private copy of the shop
order = s.get_order("LL-10423")
for key in ("customer_name", "status", "total",
            "days_since_delivery", "return_window_ends"):
    print(f"{key:20} {order[key]}")
stove = order["items"][0]
print(f"{'items[0]':20} {stove['sku']} {stove['name']}, "
      f"{stove['line_total']:.2f}")

for hit in s.search_handbook("return window", k=2):
    print(hit["id"], hit["title"], "|", hit["status"])
print("refunds:", len(s.ledger()), "in all,",
      s.ledger(order_id="LL-10423"), "on LL-10423")
