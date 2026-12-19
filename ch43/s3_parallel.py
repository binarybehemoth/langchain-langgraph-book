"""Two desks asked in one model reply run side by side."""
import time

from langchain.agents import create_agent
from langchain.tools import tool

import larch
from larch import clock
from larch.models import call, scripted


def slow(answer, **model_kwargs):        # a desk: 0.4 s per call
    def work(turn):
        clock.sleep(0.4, real=True, scale=1)  # virtual and real
        return answer
    return create_agent(scripted(work, loop=True, **model_kwargs),
                        [])

def guarded(name, agent):                # the desk behind a tool
    @tool(f"ask_{name}", description=f"Ask the {name} desk.")
    def ask(request: str) -> str:
        try:
            out = agent.invoke({"messages": [("user", request)]})
        except Exception as e:           # one desk fails, not all
            return f"Error: {type(e).__name__}"
        return out["messages"][-1].text
    return ask

both = [call("ask_orders", request="Where is LL-12006?"),
        call("ask_catalog", request="Is TNT-2041 in stock?")]
print("case               wall<0.7s  virtual  catalog desk said")
for case, config, kw in (
        ("side by side", {}, {}),
        ("max_concurrency=1", {"max_concurrency": 1}, {}),
        ("catalog fails", {}, {"fail_on": (1,)})):
    larch.reset()
    desks = [guarded("orders", slow("LL-12006 is late.")),
             guarded("catalog", slow("7 left.", **kw))]
    front = create_agent(scripted(both, "(relay)"), desks)
    start = time.perf_counter()
    out = front.invoke({"messages": [("user", "Two questions")]},
                       config)
    fast = time.perf_counter() - start < 0.7
    said = out["messages"][3].text       # the catalog's result
    print(f"{case:18} {fast!s:9}{clock.elapsed():7.2f} s  {said}")
