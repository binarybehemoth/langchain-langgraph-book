import larch
from langgraph.checkpoint.memory import InMemorySaver

from ch21.support_agent import build_agent
from ch25.turns import TURNS, ask

larch.reset()
agent = build_agent(checkpointer=InMemorySaver())
maya = {"configurable": {"thread_id": "maya-1"}}
ask(agent, TURNS[0], maya)

snap = agent.get_state(maya)            # the newest checkpoint
print(type(snap).__name__, "| values:",
      {k: len(v) for k, v in snap.values.items()})
print("next:", snap.next, "| tasks:", snap.tasks)
print("metadata:", snap.metadata["source"], snap.metadata["step"])
print("config:", list(snap.config["configurable"]))
