"""The scorecard over the gold tasks, beside larch.bench."""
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

from collections import Counter

from larch import bench
from larch.models import get_model

from ch21.support_agent import build_agent
from ch52.shop_agent import scorecard


def build(shop, seed):
    return build_agent(get_model(seed=seed), shop=shop)


card = scorecard(build, name="shop agent", repetitions=2)
print(card.table())
old = bench.run_tasks(build, seeds=(0, 1))    # since Chapter 10
same = sum(r.scores["solved"] == b.passed
           for r, b in zip(card.rows, old.rows))
print(f"larch.bench: {old.rate}\nsame verdict: {same} of 120")
cells = Counter((r.scores["solved"], r.scores["facts_ok"])
                for r in card.rows if r.repetition == 0)
print(dict(cells))                  # seed 0: (solved, facts_ok)
print("facts_ok, not solved (task:seed):", *[
    f"{r.example}:{r.repetition}" for r in card.rows
    if r.scores["facts_ok"] > r.scores["solved"]])
