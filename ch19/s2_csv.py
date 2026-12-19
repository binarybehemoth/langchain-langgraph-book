"""A spreadsheet export as a table: products.csv in SQLite."""
import csv
import re
import sqlite3
from pathlib import Path

import larch
from langchain_core.vectorstores import InMemoryVectorStore
from larch import tokens
from larch.embed import LsaEmbeddings

from ch19.readonly import authorize, run

text = (Path(larch.__file__).parent / "data" / "files" /
        "products.csv").read_text(encoding="utf-8")
rows = list(csv.DictReader(text.splitlines()))
print(f"{len(rows)} rows, {tokens.count(text):,} tokens as text")
TYPES = {"price": "REAL", "weight_g": "INTEGER", "rating": "REAL",
         "clearance": "INTEGER", "stock": "INTEGER"}
cols = ", ".join(f"{c} {TYPES.get(c, 'TEXT')}" for c in rows[0])
marks = ", ".join("?" * len(rows[0]))
db = sqlite3.connect(":memory:")
db.execute(f"CREATE TABLE products ({cols})")
db.executemany(f"INSERT INTO products VALUES ({marks})",
               [[v or None for v in r.values()]     # "" -> NULL
                for r in rows])
db.execute("PRAGMA query_only = ON")    # two layers of 19.1.4
db.set_authorizer(authorize)
print(run(db, "SELECT COUNT(*) AS n, ROUND(AVG(price), 2) AS avg "
              "FROM products WHERE category = 'tents'"))

store = InMemoryVectorStore(LsaEmbeddings.for_handbook())
store.add_texts([", ".join(f"{k}: {v}" for k, v in r.items())
                 for r in rows])               # a row, a passage
hits = store.similarity_search("average price of a tent", k=4)
prices = [float(re.search(r"price: ([\d.]+)", h.page_content)[1])
          for h in hits if "category: tents" in h.page_content]
print(f"top 4 passages: {len(prices)} tents, their average "
      f"USD {sum(prices) / len(prices):.2f}")
