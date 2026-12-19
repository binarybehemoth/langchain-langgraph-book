"""Two middleware written as decorated functions."""
import larch
from langchain.agents import AgentState
from langchain.agents.middleware import (
    ModelRequest, ModelResponse, before_model, wrap_model_call)
from langgraph.runtime import Runtime
from larch import clock, tokens
from larch.models import call, scripted

from ch21.support_agent import build_agent


@before_model
def state_size(state: AgentState, runtime: Runtime) -> None:
    print("before_model, messages:", len(state["messages"]))


@wrap_model_call
def timed(request: ModelRequest, handler) -> ModelResponse:
    messages = [request.system_message, *request.messages]
    sent = tokens.count_messages(messages, request.tools)
    start = clock.elapsed()
    response = handler(request)
    print(f"  wrap_model_call: {sent:,} tokens sent,",
          f"{clock.elapsed() - start:.2f} s")
    return response


larch.reset()
model = scripted(call("track_shipment", order_id="LL-12006"),
                 "Your parcel is late; I have asked for a trace.")
agent = build_agent(model, middleware=[state_size, timed])
agent.invoke({"messages": [("user", "Where is LL-12006?")]})
print(type(timed).__name__, type(timed).__base__.__name__,
      [n for n in agent.get_graph().nodes if "." in n])
