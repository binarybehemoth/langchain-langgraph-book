import larch
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from larch.models import scripted

larch.reset()
model = scripted("Thanks. I can look up LL-12006 for you.",
                 "You asked about order LL-12006.")
memory = InMemorySaver()            # checkpoints live here
agent = create_agent(model, [], checkpointer=memory)
config = {"configurable": {"thread_id": "t-1"}}

agent.invoke(
    {"messages": [("user", "My order is LL-12006.")]}, config)
print("call 1:", [m.type for m in model.last_turn.messages])
agent.invoke(
    {"messages": [("user", "Which order was it?")]}, config)
print("call 2:", [m.type for m in model.last_turn.messages])
history = list(agent.get_state_history(config))
print("checkpoints:", len(history))
print("steps:", [s.metadata["step"] for s in history])
