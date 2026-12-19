"""A tool whose work the client does, through an interrupt."""
import larch
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from larch.models import call, scripted

larch.reset()


@tool
def pick_size(sku: str) -> str:
    """Show a size picker in the customer's chat window and
    return the size the customer chose."""
    answer = interrupt({"widget": "size_picker", "sku": sku})
    return f"The customer chose size {answer['size']}."


model = scripted(call("pick_size", sku="BOT-4421"),
                 "Size 9.5 it is; I will start the exchange.")
agent = create_agent(model, [pick_size],
                     checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "ava-1"}}
out = agent.invoke({"messages": [("user", "Boots too small.")]},
                   cfg, version="v2")
request = out.interrupts[0].value
print("to the browser:", request)

answer = {"size": "9.5"}                 # the browser: one click
out = agent.invoke(Command(resume=answer), cfg, version="v2")
for m in out.value["messages"][2:]:
    print(f"{m.type:5}", m.content)
