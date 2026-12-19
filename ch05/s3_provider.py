"""The same agent, now talking HTTP to a provider's endpoint."""
import larch
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from larch import wire
from larch.shop.tools import make_tools

from ch05.s1_task import QUESTION, SYSTEM, TOOL_NAMES, passes

larch.reset()
with wire.serve(port=21051) as server:      # the local endpoint
    model = init_chat_model("openai:larch-sim-1", api_key="larch",
                            base_url=server.base_url)
    agent = create_agent(model, make_tools(names=TOOL_NAMES),
                         system_prompt=SYSTEM)
    result = agent.invoke({"messages": [("user", QUESTION)]})

tokens = sum(r["usage"]["total_tokens"] for r in server.responses)
print(type(model).__name__, server.calls, "requests", tokens,
      "tokens")
print("first request:", sorted(server.requests[0]))
print("passes the check:", passes(result["messages"][-1].text))
