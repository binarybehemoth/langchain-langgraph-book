"""The desk against the plain graph, on the same 180 runs."""
from collections import Counter

from ch34.agent_graph import build
from ch34.s5_compare import compare
from ch34.s6_desk import desk

pairs = compare({"graph": build, "desk": desk}, "state_ok")
for label, sign in (("desk", 1), ("graph", -1)):
    only = Counter(a.task for a, b in pairs
                   if sign * (b.state_ok - a.state_ok) > 0)
    print(f"state right only in {label}:", dict(only) or "none")
