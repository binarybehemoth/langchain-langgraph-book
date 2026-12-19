"""What the gate of 51.7 can see: how often the build fails
(the paired interval lies below zero) or only warns (the mean
falls by more than 3 points), for a true drop of 0 to 20
points, when a fifth of the answers change between two runs
for other reasons (10% up, 10% down, as k = 8 against k = 4
shows). 500 simulated comparisons per cell, seed 1; uses the
harness's resample(). Not printed; 51.7 quotes its output."""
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

from ch51.harness import resample

rng = np.random.default_rng(1)
TRIALS = 500
for n in (80, 200, 400):
    cells = []
    for drop in (0.0, 0.05, 0.10, 0.20):
        fail = warn = 0
        for _ in range(TRIALS):
            u = rng.random(n)
            d = np.where(u < 0.10 + drop, -1,
                         np.where(u < 0.20 + drop, 1, 0))
            high = resample(d)[1]
            fail += high < 0
            warn += high >= 0 and d.mean() < -0.03
        cells.append(f"-{drop:.0%} fail {fail / TRIALS:.0%}"
                     f" warn {warn / TRIALS:.0%}")
    print(f"n={n}: " + " | ".join(cells))
