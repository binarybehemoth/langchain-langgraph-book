"""Table of 51.5: do "95%" intervals hold the true rate 95% of
the time when every task is run several times?

1. The support agent of 21.7 runs the 60 gold tasks with seeds
   0 to 9 (600 runs, about 70 s): each task's share of solved
   runs stands for its true chance of success, and their mean
   is the true rate of the population of tasks.
2. 2,000 times: draw 60 tasks from that population, run each
   r times (a binomial draw), and compute two intervals:
   Wilson over the n x r runs as if they were cases, and the
   harness's estimate() over the 60 per-task shares.
3. Count how often each interval holds the true rate.
Not printed in the chapter; Table 51.1 shows its output."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"  # a real model's stay
OFF = KEYS + "^OTEL_|^LANG(SMITH|CHAIN)_(?!ENDPOINT$)"
for name in list(os.environ):  # 1. no key, no tracing setting
    if re.search(OFF, name):
        del os.environ[name]
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"
LOCAL = "http://127.0.0.1:"
for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
    if not os.environ.get(name, "").startswith(LOCAL):
        os.environ[name] = LOCAL + "9"         # 2. discard port

import numpy as np

from larch.bench import run_tasks, wilson
from larch.models import get_model

from ch21.support_agent import build_agent
from ch51.harness import estimate

report = run_tasks(lambda shop, seed: build_agent(
    get_model(seed=seed), shop=shop), seeds=tuple(range(10)))
runs: dict[str, list[bool]] = {}
for row in report.rows:
    runs.setdefault(row.task, []).append(row.passed)
p = np.array([np.mean(v) for v in runs.values()])
truth = p.mean()
print(f"true rate {truth:.3f}; tasks always solved "
      f"{(p == 1).sum()}, never {(p == 0).sum()}, "
      f"sometimes {((p > 0) & (p < 1)).sum()}")
rng = np.random.default_rng(0)
TRIALS, N = 2000, 60
for reps in (1, 3, 5, 10):
    held = {"cases": 0, "examples": 0}
    width = {"cases": 0.0, "examples": 0.0}
    for _ in range(TRIALS):
        share = rng.binomial(reps, rng.choice(p, N)) / reps
        low, high = wilson(round(share.sum() * reps), N * reps)
        held["cases"] += low <= truth <= high
        width["cases"] += high - low
        e = estimate(share)
        held["examples"] += e.low <= truth <= e.high
        width["examples"] += e.high - e.low
    cases = held["cases"] / TRIALS
    print(f"r={reps:2}: runs as cases {cases:.0%}"
          f" (width {width['cases'] / TRIALS:.2f}) | examples "
          f"{held['examples'] / TRIALS:.0%}"
          f" (width {width['examples'] / TRIALS:.2f})")
