"""A supervisor whose desk is a supervisor: what a level costs."""
from langchain.agents import create_agent

import larch
from larch import clock
from larch.cost import Budget
from larch.models import get_model

from ch43.team import (ABOUT, ASK, BOSS, as_tool, boss_model,
                       build, specialist)


def two_levels():
    model = get_model()
    service = create_agent(boss_model(), [        # a supervisor
        as_tool(specialist(n, model=model), n, ABOUT[n])
        for n in ("orders", "money")],
        system_prompt=BOSS, name="service")
    catalog = specialist("catalog", model=model)
    return create_agent(boss_model(), [           # ... under one
        as_tool(service, "service", "Service desk: orders, "
                "tracking, refunds and returns."),
        as_tool(catalog, "catalog", ABOUT["catalog"])],
        system_prompt=BOSS, name="front")

ask = {"messages": [("user", ASK["S2"])]}
for name, make in {"one level": build,
                   "two levels": two_levels}.items():
    larch.reset()
    budget, agents = Budget(), {}
    for part in make().stream(ask, {"callbacks": [budget]},
                              stream_mode="messages",
                              subgraphs=True, version="v2"):
        depth = len(part["ns"])           # one entry per level
        agents[depth] = part["data"][1]["lc_agent_name"]
    print(f"{name}: {budget.calls} model calls, "
          f"{budget.input_tokens:,} tokens in, "
          f"{clock.elapsed():.1f} s")
    print("  ", " | ".join(f"depth {d}: {a}"
                           for d, a in agents.items()))
