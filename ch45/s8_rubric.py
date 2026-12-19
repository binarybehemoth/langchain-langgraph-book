"""A rubric: the grader sends the first answer back once."""
from deepagents import RubricMiddleware, create_deep_agent

import larch
from larch.models import scripted

RUBRIC = ("- The reply names the order id.\n"
          "- The reply states the refunded amount in USD.")
ID, USD = ("The reply names the order id",
           "The reply states the refunded amount in USD")
grader = scripted(                       # structured verdicts
    {"result": "needs_revision", "explanation": "No order id.",
     "criteria": [{"name": ID, "passed": False,
                   "gap": "Name the order: LL-10423."},
                  {"name": USD, "passed": True}]},
    {"result": "satisfied", "explanation": "Both criteria met.",
     "criteria": [{"name": ID, "passed": True},
                  {"name": USD, "passed": True}]})
worker = scripted("I refunded USD 54.00 for the stove.",
                  "I refunded USD 54.00 for the stove on "
                  "LL-10423.")
log = []
larch.reset()
agent = create_deep_agent(worker, middleware=[RubricMiddleware(
    model=grader, max_iterations=3, on_evaluation=log.append)])
ask = [("user", "Settle Maya's stove.")]
out = agent.invoke({"messages": ask, "rubric": RUBRIC})
for m in out["messages"][1:]:
    print(f"{m.name or m.type:13} {m.text[:52]}")
for e in log:
    print(e["iteration"], e["result"], "|", e["explanation"])
print("calls: worker", worker.calls, "grader", grader.calls)
