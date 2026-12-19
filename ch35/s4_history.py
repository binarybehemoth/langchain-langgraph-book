"""Reading a thread: its history, limits, filters."""
import larch
from langgraph.checkpoint.memory import InMemorySaver

from ch35.flow import build

larch.reset()
saver = InMemorySaver()
graph = build(saver)
maya = {"configurable": {"thread_id": "LL-10423"},
        "metadata": {"ticket": "T-10397"}}  # Maya's ticket
graph.invoke({"order_id": "LL-10423"}, maya)
graph.invoke({"order_id": "LL-10877"},         # Jonah's tent
             {"configurable": {"thread_id": "LL-10877"}})

for s in graph.get_state_history(maya):        # newest first
    print(s.metadata["step"], s.metadata["source"], s.next,
          [t.result for t in s.tasks])
two = graph.get_state_history(maya, limit=2)
print("limit=2: ", [s.metadata["step"] for s in two])
hits = saver.list(None, filter={"ticket": "T-10397", "step": -1})
print("ticket:  ", [c.config["configurable"]["thread_id"]
                    for c in hits])
