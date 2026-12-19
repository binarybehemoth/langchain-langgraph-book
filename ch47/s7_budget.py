"""The triage job under a daily budget: hard stop, then a gate."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

import larch
from larch.cost import Budget, BudgetExceeded

from ch47 import jobs


def build(more) -> StateGraph:
    """The graph of jobs.py with another `more`."""
    g = StateGraph(jobs.Job)
    g.add_node("plan", jobs.plan)
    g.add_node("work", jobs.work)
    g.add_edge(START, "plan")
    g.add_edge("plan", "work")
    g.add_conditional_edges("work", more, ["work", END])
    return g


def gate(budget: Budget):
    """`more`, but stop when the next batch would pass the cap."""
    def more(state):
        batch = budget.usd / max(budget.calls, 1) * jobs.BATCH
        if budget.usd + batch > budget.max_usd:
            return END                      # stop between steps
        return jobs.more(state)
    return more


for gated in (False, True):
    larch.reset()
    saver, calls, days, left = InMemorySaver(), 0, 0, 400
    config = {"configurable": {"thread_id": "triage"}}
    while left:
        days += 1
        budget = Budget(max_usd=0.02)       # one day's money
        more = gate(budget) if gated else jobs.more
        app = build(more).compile(checkpointer=saver)
        try:
            app.invoke({}, config | {"callbacks": [budget]})
        except BudgetExceeded:
            pass                            # stopped mid-batch
        calls += budget.calls
        values = app.get_state(config).values
        left = 400 - len(values["done"]) - len(values["failed"])
    print(f"gate {gated!s:5}: {days} days, {calls} calls,",
          f"{calls - 400} paid twice")
