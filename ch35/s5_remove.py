"""Removing one message from a thread with update_state."""
import larch
from langchain.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from larch.models import scripted

from ch34.agent_graph import build

larch.reset()
saver = InMemorySaver()
agent = build(scripted("I only need the last four digits."),
              checkpointer=saver)
cfg = {"configurable": {"thread_id": "maya-6"}}
agent.invoke({"messages": [("user", "Refund LL-10423 to my card "
                            "5524 8812 3345 4417.")]}, cfg)
card = agent.get_state(cfg).values["messages"][0]
agent.update_state(cfg, {"messages": [RemoveMessage(id=card.id)]})

snap = agent.get_state(cfg)
print(snap.metadata["source"], snap.metadata["step"], snap.next,
      [m.type for m in snap.values["messages"]])
kept = [t.metadata["step"] for t in saver.list(cfg)  # raw rows
        if "3345" in f"{t.checkpoint}{t.pending_writes}"]
print("number still in steps:", kept)
