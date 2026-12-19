"""A decision model picks the model for a whole run (23.5)."""
import warnings

import larch
from langchain.agents.middleware import (
    ModelChoice, ModelRouterMiddleware)
from larch.models import scripted

from ch21.support_agent import build_agent
from s5_rules import Rules

warnings.filterwarnings("ignore", message=".*is in beta")
COMPLAINT = ("My stove broke on the first trip, the tent leaked, "
             "and nobody answered my email for a week. LL-10423")
larch.reset()
rules = Rules()
cheap = scripted("Mini: we open at 09:00.", loop=True)
strong = scripted("Pro: I am sorry; let me look.", loop=True)
own = scripted("Never used.", loop=True)
router = ModelRouterMiddleware(
    choices={"simple": ModelChoice(cheap, "One short question."),
             "hard": ModelChoice(strong, "Several issues.")},
    instructions="Pick the cheapest model that can answer.",
    classifier=rules)
agent = build_agent(own, middleware=[router])
for text in ("Are you open on Saturday?", COMPLAINT):
    out = agent.invoke({"messages": [("user", text)]})
    route = out["model_route"]                 # a new state key
    print(f"{route.choice:6} {route.confidence}",
          out["messages"][-1].text)
print("classifier calls:", rules.calls, "| own model calls:",
      own.calls)
