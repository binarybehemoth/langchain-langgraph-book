"""One agent whose prompt and tools follow a state key."""
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.messages import SystemMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from typing_extensions import NotRequired

import larch
from larch.cost import Budget
from larch.models import call, scripted
from larch.shop.tools import make_tools

ORDERS = "You answer order questions."     # as in s1_handoff.py
MONEY = "You refund up to USD 100."
ROLES = {"orders": (ORDERS, {"get_order", "transfer_to_money"}),
         "money": (MONEY, {"refund_order", "transfer_to_orders"})}


class RoleState(AgentState):
    role: NotRequired[str]


class Roles(AgentMiddleware):
    state_schema = RoleState            # adds the key "role"

    def wrap_model_call(self, request, handler):
        role = request.state.get("role", "orders")
        prompt, names = ROLES[role]
        return handler(request.override(
            system_message=SystemMessage(prompt),
            tools=[t for t in request.tools if t.name in names]))


def switch(to: str, about: str):
    @tool(f"transfer_to_{to}", description=about)
    def transfer(runtime: ToolRuntime) -> Command:
        done = ToolMessage(f"You are now the {to} desk.",
                           tool_call_id=runtime.tool_call_id)
        return Command(update={"role": to, "messages": [done]})
    return transfer


plan = [call("get_order", order_id="LL-10423"),
        call("transfer_to_money"),
        call("refund_order", order_id="LL-10423", amount=54.0,
             reason="defective igniter"),
        "Done: USD 54.00 goes back to your card.",
        "Within 5 business days of today."]


def decide(turn):                        # the scripted model
    print(turn.call, f"{turn.system:26}",
          *sorted(turn.tool_names))
    return plan[turn.call - 1]


larch.reset()
agent = create_agent(
    scripted(decide, loop=True),
    [*make_tools(names=("get_order", "refund_order")),
     switch("money", "Refunds and returns."),
     switch("orders", "Order questions.")],
    middleware=[Roles()], checkpointer=InMemorySaver())
spent = Budget()
cfg = {"configurable": {"thread_id": "maya-2"},
       "callbacks": [spent]}
for said in ("My Spark 2 stove from LL-10423 is defective. "
             "Refund it. maya.ortiz@fernmail.example",
             "When will I see the money?"):
    out = agent.invoke({"messages": [("user", said)]}, cfg)
print(f"role: {out['role']} | {len(out['messages'])} messages, "
      f"{spent.calls} model calls, {spent.input_tokens:,} tokens")
