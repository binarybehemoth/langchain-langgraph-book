"""A nested run seen from outside: parts, step limit, errors."""
from langgraph.errors import GraphRecursionError

import larch
from larch.shop import ServiceError
from ch39.s2_shared import help_desk

larch.reset()
order = {"order_id": "LL-10877"}
for part in help_desk.stream(order, subgraphs=True, version="v2"):
    ns = part["ns"]                      # (): the graph you ran
    who = ns[-1].split(":")[0] if ns else "help_desk"
    print(f"{who:11} {len(ns)} {list(part['data'])}")

for limit in (3, 4):                     # 3 + 2 nodes ran in all
    try:
        help_desk.invoke(order, {"recursion_limit": limit})
        print(f"recursion_limit={limit}: finished")
    except GraphRecursionError as e:
        print(f"recursion_limit={limit}: {type(e).__name__}")

try:                                     # no such order
    help_desk.invoke({"order_id": "LL-99999"})
except ServiceError as e:
    print(f"{type(e).__name__}: {e}")
    print(*(n.split(" and id")[0] for n in e.__notes__), sep="\n")
