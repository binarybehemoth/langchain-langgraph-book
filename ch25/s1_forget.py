import larch
from langgraph.checkpoint.memory import InMemorySaver

from ch21.support_agent import build_agent
from ch25.turns import TURNS, ask

larch.reset()
maya = {"configurable": {"thread_id": "maya-1"}}
for saver in (None, InMemorySaver()):   # without, then with
    agent = build_agent(checkpointer=saver)
    for text in (TURNS[0], TURNS[-1]):  # two turns, two runs
        out = ask(agent, text, maya)
        print(len(out["messages"]), "messages:",
              out["messages"][-1].text[:50])
