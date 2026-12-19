"""Figure of 48.3.1: one A2A exchange as a message sequence.

The messages restate what s3_ask_carrier.py sends and receives;
larch.draw.sequence lays them out in the house style.
"""
from langchain.messages import AIMessage, HumanMessage

from larch import draw

SHOP, CARRIER = "shop assistant", "carrier's agent"
steps = [
    HumanMessage("GET agent-card.json", name=SHOP),
    AIMessage("card: name, description, skills, url"),
    HumanMessage("SendMessage 'Please trace PP5895484918.'",
                 name=SHOP),
    AIMessage("task 1: INPUT_REQUIRED, 'May we open it?'"),
    HumanMessage("SendMessage 'yes' (taskId: task 1)", name=SHOP),
    AIMessage("task 1: COMPLETED, 'relabeled, due December 3'"),
]
print(draw.sequence(steps, width=800, max_chars=60,
                    lanes=(SHOP, CARRIER)))
