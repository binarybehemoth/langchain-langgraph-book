"""The raw checkpoint before act, field by field."""
import larch
from langgraph.checkpoint.memory import InMemorySaver
from larch.show import table

from ch35.flow import build

larch.reset()
saver = InMemorySaver()
graph = build(saver)
cfg = {"configurable": {"thread_id": "LL-10423"}}
graph.invoke({"order_id": "LL-10423"}, cfg)

before_act = next(s.config for s in graph.get_state_history(cfg)
                  if s.next == ("act",))
tup = saver.get_tuple(before_act)       # a CheckpointTuple
cp, rows = tup.checkpoint, []
values = cp["channel_values"]           # absent: nothing stored
num = lambda v: int(v.split(".")[0])    # "000...04.0.83..." -> 4
for ch, ver in cp["channel_versions"].items():
    seen = [f"{node} {num(v[ch])}"
            for node, v in cp["versions_seen"].items() if ch in v]
    value = repr(values[ch])[:20] if ch in values else "-"
    rows.append([ch, value, num(ver), ", ".join(seen)])
table(rows, ["channel", "value", "ver", "seen by"])
print("metadata:", tup.metadata)
print("updated: ", cp["updated_channels"])
print("pending: ", [(c, v) for _, c, v in tup.pending_writes])
