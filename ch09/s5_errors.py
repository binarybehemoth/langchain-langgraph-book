import larch
from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ProviderStrategy, StructuredOutputError, ToolStrategy)
from langchain_openai import ChatOpenAI
from larch import wire
from larch.models import call, scripted
from pydantic import ValidationError

from ch09.triage import Triage

larch.reset()
ASK = "The Spark 2 igniter stopped clicking. LL-10423."
BAD = {"category": "broken stove", "urgency": "very high"}
GOOD = {"category": "defect", "urgency": "high",
        "order_id": "LL-10423"}

try:
    scripted(BAD).with_structured_output(Triage).invoke(ASK)
except ValidationError as e:
    print(type(e).__name__, [err["loc"][0] for err in e.errors()])
with wire.serve(scripted(BAD), port=21091) as srv:
    gpt = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url)
    try:
        gpt.with_structured_output(Triage,
                                   include_raw=True).invoke(ASK)
    except ValidationError as e:
        print("ChatOpenAI, include_raw=True:", type(e).__name__)

model = scripted(call("Triage", **BAD), call("Triage", **GOOD))
agent = create_agent(model, [],
                     response_format=ToolStrategy(Triage))
state = agent.invoke({"messages": [("user", ASK)]})
print("calls:", model.calls, "|", state["structured_response"])
note = state["messages"][2].content.splitlines()  # the retry note
print(note[0][:58], "...")
print("   ...", note[-1].strip())

agent = create_agent(scripted(BAD), [],
                     response_format=ProviderStrategy(Triage))
try:
    agent.invoke({"messages": [("user", ASK)]})
except StructuredOutputError as e:          # no second try
    print("ProviderStrategy ->", type(e).__name__)
