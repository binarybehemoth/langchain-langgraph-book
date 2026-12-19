"""S10 as a capable model would work it: a script plays it."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from ch65.analyst.agent import build
from ch65.analyst.data import open_data
from larch import shop
from larch.models import call, scripted

ASK = "Which category earned most last quarter?"
WHERE = """WHERE o.status NOT IN ('cancelled', 'returned')
  AND o.placed_at >= '2026-07-01'
  AND o.placed_at < '2026-10-01'"""
WHOLE = f"""SELECT ROUND(SUM(subtotal), 2) AS sales
FROM orders o
{WHERE}"""
PARTS = f"""SELECT p.category,
  ROUND(SUM(i.quantity * i.unit_price), 2) AS sales
FROM orders o JOIN order_items i USING (order_id)
  JOIN products p USING (sku)
{WHERE}
GROUP BY p.category ORDER BY sales DESC"""
FAN_OUT = PARTS.replace("i.quantity * i.unit_price", "o.total")
CODE = """total = sum(row['sales'] for row in parts)
for row in parts[:3]:
    share = round(100 * row['sales'] / total)
    print(f"{row['category']}: USD {row['sales']:,.2f},"
          f" {share}%")
print(f"all categories: USD {total:,.2f}")"""
ANSWER = """Tents earned most last quarter (July to September
2026): USD 32,149.00, 28% of the USD 115,746.00 the shop sold.
Packs came second with USD 16,811.00, boots third with USD
16,676.00. Counted: the price of the goods on orders that were
not canceled or returned, without shipping fees and discounts."""


def lead(*, slips: bool = True):
    """The analyst's part, with two slips a real one makes."""
    parts = dict(name="parts", parts_of="whole",
                 asks="What did each category sell last quarter?")
    return scripted(
        call("run_sql", query=WHOLE, name="whole",
             asks="How much did the shop sell last quarter?"),
        *([call("run_sql", query=FAN_OUT, **parts)] * slips),
        call("run_sql", query=PARTS, **parts),
        call("python", code=CODE),
        call("chart", table="parts",
             title="Sales by category, July to September 2026"),
        *([ANSWER.replace("28%", "30%")] * slips),
        ANSWER)


def worked(folder=None, **kwargs) -> dict:
    """The whole run: the state the analyst ends with."""
    agent = build(lead(**kwargs), open_data(shop.open()),
                  folder=folder)
    return agent.invoke({"messages": [("human", ASK)]})
