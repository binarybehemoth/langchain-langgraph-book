"""A tool that updates the agent's state with a Command."""
import larch
from langchain.agents import AgentState, create_agent
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from larch import shop
from larch.models import call, scripted

larch.reset()


class ShopState(AgentState):
    verified_email: str | None       # a key of your own


@tool
def verify_customer(order_id: str, email: str,
                    runtime: ToolRuntime) -> Command:
    """Check that the email is the one on the order."""
    ok = shop.get_order(order_id)["email"] == email.lower()
    reply = ToolMessage("Verified." if ok else "No match.",
                        tool_call_id=runtime.tool_call_id)
    return Command(update={
        "verified_email": email if ok else None,
        "messages": [reply]})


model = scripted(call("verify_customer", order_id="LL-10423",
                      email="maya.ortiz@fernmail.example"),
                 "Thank you, you are verified.")
agent = create_agent(model, [verify_customer],
                     state_schema=ShopState)
out = agent.invoke({"messages": [("user", "Hi")]})
print(out["verified_email"], "|", out["messages"][2].content)
