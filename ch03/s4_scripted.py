"""The scripted model: you write what the model says."""
import larch
from langchain.agents import create_agent
from larch.models import call, scripted
from larch.shop.tools import SUPPORT
from larch.show import show

larch.reset()
model = scripted(call("get_order", order_id="LL-10423"),   # 1
                 "LL-10423 was delivered on November 22.")  # 2
agent = create_agent(model, SUPPORT)
result = agent.invoke(
    {"messages": [("user", "Did my order LL-10423 arrive?")]})

show(result)
turn = model.last_turn                  # what call 2 received
print("calls:", model.calls, "| tools sent:", len(turn.tools),
      "| messages:", [m.type for m in turn.messages])
