"""Three smoke tests: the libraries, the shop, real HTTP."""
from importlib.metadata import version

import larch
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from larch import wire
from larch.models import get_model, scripted
from larch.shop.tools import SUPPORT

# 1. the libraries import and a model answers
assert scripted("Ready.").invoke("Hi?").text == "Ready."
print("1 OK", "langchain", version("langchain"),
      "langgraph", version("langgraph"))

# 2. the shop, a tool call, an answer built on its result
larch.reset()
agent = create_agent(get_model(), SUPPORT)
out = agent.invoke({"messages": [("user", "Where is my order "
                   "LL-12006? sofia.brandt@mailhaven.example")]})
calls = [c["name"] for m in out["messages"] if m.type == "ai"
         for c in m.tool_calls]
assert "track_shipment" in calls, calls
assert "Pinecrest Parcel" in out["messages"][-1].text
print("2 OK", calls)

# 3. a provider's client over real HTTP on 127.0.0.1
with wire.serve(scripted("Hello."), port=21030) as srv:
    llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url)
    assert llm.invoke("Hi?").text == "Hello."
    print("3 OK", srv.log)
