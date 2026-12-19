"""One pause, two requests: reject one, respond to the other."""
import textwrap

import larch
from langchain.tools import tool
from langgraph.types import Command
from larch.models import call
from larch.shop.tools import SUPPORT_NAMES, make_tools

from review import ASK, GATE, TENT, Ctx, build


@tool
def ask_supervisor(question: str) -> str:
    """Ask the supervisor on duty a question and wait."""
    raise NotImplementedError("a person answers, never this code")


larch.reset()
gate = {**GATE,
        "ask_supervisor": {"allowed_decisions": ["respond"]}}
tools = [*make_tools(names=SUPPORT_NAMES), ask_supervisor]
both = [TENT, call("ask_supervisor", question="Send a new hub?")]
agent = build(both, "Done.", gate=gate, tools=tools)
config = {"configurable": {"thread_id": "jonah-2"}}
out = agent.invoke(ASK, config, version="v2", context=Ctx())
asked = out.interrupts[0].value["action_requests"]
print(len(out.interrupts), "pause:", [a["name"] for a in asked])
out = agent.invoke(Command(resume={"decisions": [
    {"type": "reject", "message": "Under warranty: send a hub."},
    {"type": "respond", "message": "Yes, by express."}]}),
    config, version="v2", context=Ctx("ST-03"))
for m in out.value["messages"][2:4]:
    print(textwrap.fill(f"{m.name} ({m.status}): {m.text}", 66,
                        subsequent_indent="  "))
