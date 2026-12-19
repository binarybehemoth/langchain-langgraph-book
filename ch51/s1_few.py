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

from ch51.harness import Experiment

four = Experiment.load("k4.json").per_example("correct")
two = Experiment.load("k2.json").per_example("correct")
ids = sorted(four)
a = np.array([four[i] for i in ids])        # 1.0 right, 0.0 wrong
b = np.array([two[i] for i in ids])
print(f"all 80: k=4 right {a.sum():.0f}, k=2 right {b.sum():.0f}")
for n in (5, 10, 20, 40):
    rng = np.random.default_rng(n)          # same draws every run
    pick = rng.integers(0, len(ids), (20_000, n))   # n at random
    gap = a[pick].sum(axis=1) - b[pick].sum(axis=1)
    print(f"{n:2} questions: k=4 ahead {np.mean(gap > 0):.0%},"
          f" tie {np.mean(gap == 0):.0%},"
          f" k=2 ahead {np.mean(gap < 0):.0%}")
