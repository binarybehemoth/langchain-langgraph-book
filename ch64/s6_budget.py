"""The same brief with USD 0.012 to spend: what is left out?"""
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

from ch64.scout.agent import REPORT, build
from ch64.scout.briefs import WEEK
from ch64.scout.budget import Frugal
from ch64.scout.report import OPEN

for limit in (None, 0.012):
    larch.reset()
    budget = Budget(max_usd=limit)
    rules = [Frugal(budget, reserve=0.005)] if limit else []
    scout = build(WEEK.lead(), model=get_model(),  # lead SCRIPTED
                  middleware=rules)
    config = {"callbacks": [budget], "recursion_limit": 40,
              "max_concurrency": 1}    # one researcher at a time
    out = scout.invoke({"messages": [("user", WEEK.title)]},
                       config)
    report = out["files"][REPORT]["content"]
    print(f"limit {limit}: {budget.calls} model calls,",
          f"{budget.tokens:,} tokens, USD {budget.usd:.4f}")
    gaps = report.partition(OPEN)[2].split("\n\n")[1]
    for gap in gaps.splitlines():          # "- question (why)"
        ask, _, why = gap[2:].rpartition(" (")
        print(f"  {ask[:30]}... ({why}")
