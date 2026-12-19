"""Middleware for a tool you do not own: report chosen errors."""
import larch
from langchain.agents import create_agent
from langchain.agents.middleware import ToolErrorMiddleware
from langchain.tools import tool
from larch.models import call, scripted

larch.reset()


@tool
def carrier_eta(order_id: str) -> str:
    """Ask the carrier for a parcel's current ETA."""
    raise TimeoutError("carrier API timed out after 10 s")


def on_error(exc: Exception, request) -> str | None:
    if isinstance(exc, TimeoutError):
        return (f"{request.tool_call['name']} timed out; say "
                "that the ETA follows by email.")
    return None                      # anything else propagates


model = scripted(call("carrier_eta", order_id="LL-12006"),
                 "The carrier is slow; the ETA follows by email.")
agent = create_agent(model, [carrier_eta],
                     middleware=[ToolErrorMiddleware(on_error)])
result = agent.invoke({"messages": [("user", "ETA?")]})
reply = result["messages"][2]
print(reply.status, "|", reply.content)
