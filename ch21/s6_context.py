"""Who is asking comes from the login, as runtime context."""
import json
from dataclasses import dataclass

import larch
from langchain.tools import ToolRuntime, tool
from larch import shop
from larch.models import call, scripted

from ch21.support_agent import build_agent


@dataclass(frozen=True)
class Caller:                       # filled in by your login code
    user: str                       # an email or a staff id
    role: str                       # "customer" or "staff"


@tool
def search_handbook(query: str,
                    runtime: ToolRuntime[Caller]) -> dict:
    """Search the shop's handbook; cite the ids you use."""
    hits = shop.search_handbook(query, k=10)
    if runtime.context.role != "staff":     # the rule of 17.4
        hits = [h for h in hits if h["audience"] == "public"
                and h["status"] == "current"]
    return {"results": hits[:4]}


larch.reset()
ASK = {"messages": [("user", "Who approves my tent refund?")]}
SEARCH = call("search_handbook", query="refund approval above "
              "USD 100")
agent = build_agent(scripted(SEARCH, "(the answer)", loop=True),
                    tools=[search_handbook],
                    context_schema=Caller)
for caller in (Caller("jonah.whitley@quartzpost.example",
                      "customer"), Caller("ST-03", "staff")):
    out = agent.invoke(ASK, context=caller)
    found = json.loads(out["messages"][2].content)["results"]
    print(f"{caller.role:8} sees", [h["id"] for h in found])
try:
    agent.invoke(ASK)                       # context forgotten
except AttributeError as e:
    print(type(e).__name__, e)
