"""update_state: whose work an update replaces decides what runs."""
import larch
from langgraph.checkpoint.memory import InMemorySaver

from ch35.flow import build
from larch import shop

larch.reset()
graph = build(InMemorySaver())
jonah = {"configurable": {"thread_id": "LL-10877"}}
graph.invoke({"order_id": "LL-10877"}, jonah)  # USD 349.00: "ask"
done = graph.get_state(jonah)
ok = {"decision": "refund", "approved_by": "ST-03",
      "log": ["ST-03"]}                  # the supervisor says yes
for node in ("lookup", "decide"):
    new = graph.update_state(done.config, ok, as_node=node)
    snap = graph.get_state(new)
    print(f"as {node}:", snap.metadata["source"],
          snap.metadata["step"], snap.next, snap.values["log"])
graph.invoke(None, new)                    # runs act only
print("ledger:", [(r["amount"], r["approved_by"])
                  for r in shop.default().ledger("LL-10877")])
