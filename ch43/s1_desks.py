"""Three requests through the supervisor; one bad description."""
from langchain.agents import create_agent

import larch
from larch import shop
from larch.models import get_model

from ch43.team import (ABOUT, ASK, BOSS, TEAMS, as_tool,
                       boss_model, build, specialist)

def run(name, team):                     # desk, messages, answer
    out = team.invoke({"messages": [("user", ASK[name])]})
    said = out["messages"]
    desk, text = said[1].tool_calls[0]["name"], said[-1].text
    print(f"{name:5} {desk:11} {len(said)} {text[:41]}...")

for name in ASK:
    larch.reset()
    run(name, build())                   # the team of team.py

larch.reset()                            # one description changed
about = dict(ABOUT, orders="Orders desk: order status, tracking,"
             " refunds of broken items, accounts.")
model = get_model()
desks = [as_tool(specialist(n, model=model), n, about[n])
         for n in TEAMS]
run("S2", create_agent(boss_model(), desks, system_prompt=BOSS))
print("ledger of LL-10423:", shop.default().ledger("LL-10423"))
