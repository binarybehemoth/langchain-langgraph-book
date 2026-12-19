"""The door: a file beside the shop's data, and what it refuses."""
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

import csv
import sqlite3
import tempfile
from pathlib import Path

import larch
from larch import shop

from ch65.analyst.data import open_data, select

TARGETS = {"tents": 30000, "packs": 18000, "boots": 16000,
           "sleeping-bags": 13000, "apparel": 9000,
           "electronics": 6500, "sleeping-pads": 5000,
           "water": 5000, "stoves": 4500, "accessories": 3500,
           "cookware": 3000, "lights": 2500}  # a planning sheet
BELOW = """SELECT t.category, t.target,
  ROUND(SUM(i.quantity * i.unit_price), 2) AS sales
FROM targets t JOIN products p USING (category)
  JOIN order_items i USING (sku) JOIN orders o USING (order_id)
WHERE o.status NOT IN ('cancelled', 'returned')
  AND o.placed_at >= '2026-07-01' AND o.placed_at < '2026-10-01'
GROUP BY t.category HAVING sales < t.target
ORDER BY sales - t.target LIMIT 3"""

larch.reset()
with tempfile.TemporaryDirectory() as folder:   # gone after it
    sheet = Path(folder) / "targets.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("category", "target"),
                                 *TARGETS.items()])
    con = open_data(shop.open(), targets=sheet)
for row in select(con, BELOW)[0]:     # the file joined with orders
    print(row)
print(select(con, "SELECT name, card_last4 FROM customers"
                  " LIMIT 1"))
rows, more = select(con, "SELECT * FROM orders")
print(len(rows), "rows, more:", more)
for what, sql in {"delete": "DELETE FROM orders",
                  "drop": "DROP TABLE targets",
                  "attach": "ATTACH DATABASE 'x.db' AS x",
                  "pragma": "PRAGMA query_only = off",
                  "two at once": "SELECT 1; DELETE FROM orders",
                  "huge join": "SELECT COUNT(*) FROM orders a,"
                               " orders b, orders c"}.items():
    try:
        select(con, sql)
    except sqlite3.Error as error:
        print(f"{what:11} -> {error}")
