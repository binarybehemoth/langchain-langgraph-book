"""What the engine asks of a checkpointer, counted."""
from collections import Counter

import larch
from langgraph.checkpoint.memory import InMemorySaver

from ch35.flow import build


class Counting(InMemorySaver):          # counts calls it receives
    calls = Counter()

for name in ("get_tuple", "list", "put", "put_writes"):
    def counted(self, *args, _name=name, **kwargs):
        Counting.calls[_name] += 1      # count, then do the work
        method = getattr(InMemorySaver, _name)
        return method(self, *args, **kwargs)
    setattr(Counting, name, counted)

def calls(label, action):
    Counting.calls.clear()
    action()
    print(f"{label:12}", dict(sorted(Counting.calls.items())))

larch.reset()
graph = build(Counting())
cfg = {"configurable": {"thread_id": "LL-10423"}}
order, note = {"order_id": "LL-10423"}, {"log": ["checked"]}
calls("invoke", lambda: graph.invoke(order, cfg))
calls("get_state", lambda: graph.get_state(cfg))
calls("history", lambda: list(graph.get_state_history(cfg)))
calls("update_state", lambda: graph.update_state(cfg, note))
