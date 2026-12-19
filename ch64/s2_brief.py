"""Five questions: the scripted lead plans and delegates."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import larch
from larch.cost import Budget
from larch.models import get_model

from ch64.scout.agent import build
from ch64.scout.briefs import WEEK

larch.reset()
lead = WEEK.lead()                # SCRIPTED: the lead's decisions
scout = build(lead, model=get_model())     # steady researchers
budget = Budget()                          # counts every call
out = scout.invoke({"messages": [("user", WEEK.title)]},
                   {"callbacks": [budget], "recursion_limit": 40})
for m in out["messages"][1:]:
    who = "script" if m.type == "ai" else m.type
    calls = [c["name"] for c in getattr(m, "tool_calls", [])]
    print(f"{who:6}", calls or m.text[:52])
seen = lead.last_turn.input_tokens        # the lead's last call
print(f"the lead's last call read {seen:,} tokens;",
      f"the whole job {budget.input_tokens:,}")
