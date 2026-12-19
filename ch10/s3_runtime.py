"""A tool that reads the runtime context and the state."""
from dataclasses import dataclass

import larch
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from larch import shop
from larch.models import call, scripted

larch.reset()


@dataclass
class Ctx:
    customer_email: str      # from the login, not the model


@tool
def my_orders(limit: int, runtime: ToolRuntime[Ctx]) -> dict:
    """The signed-in customer's latest orders, newest first."""
    email = runtime.context.customer_email
    orders = shop.list_orders(email, limit=limit)
    return {"messages": len(runtime.state["messages"]),
            "orders": [o["order_id"] for o in orders]}


print("the model can fill:", list(my_orders.args))
model = scripted(call("my_orders", limit=3),
                 "Your three latest orders are listed above.")
agent = create_agent(model, [my_orders], context_schema=Ctx)
out = agent.invoke(
    {"messages": [("user", "What did I order lately?")]},
    context=Ctx("maya.ortiz@fernmail.example"))
print(out["messages"][2].content)
