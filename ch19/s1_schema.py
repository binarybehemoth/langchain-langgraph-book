"""The schema as context, and the values a question names."""
import larch
from larch import shop, tokens
from larch.shop import db

larch.reset()
s = shop.open()                       # a private copy of the shop
print(f"{db.SCHEMA.count('CREATE TABLE')} tables: "
      f"{tokens.count(db.SCHEMA):,} tokens of DDL")
for r in s.query("SELECT sku, name FROM products "
                 "WHERE name LIKE ?", "%fuel%"):
    print(f"-- {r['sku']} is {r['name']}")
