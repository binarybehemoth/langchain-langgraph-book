"""What comes back: four ways, in the supervisor's tokens."""
from typing import Literal

from langchain.agents import AgentState, create_agent
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import get_buffer_string
from langgraph.types import Command
from pydantic import BaseModel
from typing_extensions import NotRequired

import larch
from larch import tokens
from larch.models import get_model

from ch43.team import (ABOUT, ASK, BOSS, TEAMS, boss_model,
                       specialist)


class Front(AgentState):                 # the supervisor's state
    findings: NotRequired[list[dict]]

class Finding(BaseModel):                # a desk's typed report
    order_id: str | None
    outcome: Literal["refunded", "ticket opened", "answered"]

def desk_tool(name, way, model):
    fmt = Finding if way == "structured" else None
    desk = specialist(name, model=model, response_format=fmt)

    @tool(f"ask_{name}", description=ABOUT[name])
    def ask(request: str, runtime: ToolRuntime) -> str | Command:
        out = desk.invoke({"messages": [("user", request)]})
        said = out["messages"]
        if way == "structured":          # fields, as JSON text
            return out["structured_response"].model_dump_json()
        if way == "transcript":          # everything the desk saw
            return get_buffer_string(said)
        if way == "last":                # the desk's answer
            return said[-1].text
        used = [c["name"] for m in said if m.type == "ai"
                for c in m.tool_calls]   # "command": answer to
        answer = ToolMessage(said[-1].text,    # the model, facts
                             tool_call_id=runtime.tool_call_id)
        return Command(update={"messages": [answer],   # to state
                               "findings": [{"desk": name,
                                             "tools": used}]})
    return ask

print(f"{'way':11} {'back':>5} {'supervisor in':>14}")
for way in ("last", "structured", "transcript", "command"):
    back = boss_in = 0
    for request in ASK.values():         # S1, S2, stock
        larch.reset()
        model = get_model()
        front = create_agent(
            boss_model(),
            [desk_tool(n, way, model) for n in TEAMS],
            system_prompt=BOSS, state_schema=Front)
        out = front.invoke({"messages": [("user", request)]})
        result = out["messages"][2].text   # what came back
        back += tokens.count(result)
        boss_in += sum(m.usage_metadata["input_tokens"]
                       for m in out["messages"] if m.type == "ai")
    print(f"{way:11} {back / 3:5.0f} {boss_in / 3:14,.0f}")
    if way == "structured":
        claim = result                   # of the stock question
print("claim:", claim)
fact = out["findings"][0]               # written by code
print("fact:  the", fact["desk"], "desk ran", *fact["tools"])
