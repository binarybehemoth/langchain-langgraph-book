"""Figure for 25.3: the checkpoints of Maya's first turn."""
import larch
from langgraph.checkpoint.memory import InMemorySaver
from larch import draw

from ch21.support_agent import build_agent
from ch25.turns import TURNS, ask

larch.reset()
agent = build_agent(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "maya-1"}}
ask(agent, TURNS[0], config)
history = list(agent.get_state_history(config))
print(draw.timeline(history))
