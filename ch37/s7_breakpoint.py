"""Breakpoints: step through the refund workflow node by node."""
import larch
from langgraph.checkpoint.memory import InMemorySaver

from ch36.refund_flow import S6, build

larch.reset()
graph = build(checkpointer=InMemorySaver())        # 36.3
config = {"configurable": {"thread_id": "debug"}}
out = graph.invoke(S6, config, interrupt_after="*", version="v2")
while (snap := graph.get_state(config)).next:      # stopped
    print(snap.values["log"][-1], "->", snap.next, out.interrupts)
    out = graph.invoke(None, config, interrupt_after="*",
                       version="v2")
print("done:", snap.values["log"])
