"""What goes down: the model's task, plus the facts code knows."""
from dataclasses import dataclass
from textwrap import fill

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool

import larch
from larch.models import call, scripted

from ch43.team import ABOUT, specialist


@dataclass(frozen=True)
class Customer:                    # who signed in (21.6, 40.2)
    email: str

def money_tool(add_facts):
    money = specialist("money")    # steady simulated assistant

    @tool("ask_money", description=ABOUT["money"])
    def ask(request: str, runtime: ToolRuntime[Customer]) -> str:
        if add_facts:              # code adds what code knows
            email = runtime.context.email
            request += f" Verified email: {email}."
        line = "down: " + request
        print(fill(line, 64, subsequent_indent="  "))
        out = money.invoke({"messages": [("user", request)]})
        return out["messages"][-1].text
    return ask

task = "Refund the broken stove on order LL-10423."  # no email
for add_facts in (False, True):
    larch.reset()
    boss = scripted(call("ask_money", request=task), "(relay)")
    front = create_agent(boss, [money_tool(add_facts)],
                         context_schema=Customer)
    out = front.invoke(
        {"messages": [("user", "My stove broke, refund it.")]},
        context=Customer("maya.ortiz@fernmail.example"))
    print("back:", out["messages"][2].text[:57] + "...")
