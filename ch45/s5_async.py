"""An async subagent, inspected; running it needs a server."""
import warnings
from textwrap import fill

from deepagents import AsyncSubAgent, create_deep_agent

import larch
from larch import tokens
from larch.models import scripted

larch.reset()
triage = AsyncSubAgent(name="triage", graph_id="triage",
                       description="Labels a batch of tickets.",
                       url="http://127.0.0.1:21450")
model = scripted("Nothing to start.")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    agent = create_deep_agent(model, subagents=[triage])
agent.invoke({"messages": [("user", "Any tickets?")]})
new = [t for t in model.last_turn.tools
       if "async" in t["function"]["name"]]
print(fill(" ".join(t["function"]["name"] for t in new), 66))
print(f"{tokens.count_tools(new):,} tokens of schemas;",
      "warnings:", [w.category.__name__ for w in caught])
