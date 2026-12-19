"""The taxonomy of s1_taxonomy.py at three skill levels.

Compares skill levels, so it names the weak and strong simulators
(the middle column is get_model(seed=seed), as in s1_taxonomy.py).
About 65 s.
"""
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
from s1_taxonomy import why

REASONS = ["crashed", "obeyed a hidden instruction",
           "called no tool", "stopped too early",
           "took a wrong tool", "wrong arguments or order",
           "did too much"]
columns = {}
for level in ("sim-weak", None, "sim-strong"):
    report = bench.run_tasks(
        lambda shop, seed: build_agent(
            get_model(level, seed=seed), shop=shop),
        seeds=(0, 1, 2))
    columns[level or "sim"] = Counter(map(why, report.failures()))
    columns[level or "sim"]["solved"] = report.rate.k
print(f"{'':28} {'weak':>5} {'sim':>5} {'strong':>6}")
for reason in REASONS + ["solved"]:
    print(f"{reason:28}", *(f"{c[reason]:5}" for c in
                            columns.values()))
