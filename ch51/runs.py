"""Saves the scores that 51.1 and 51.7 read: the policy chain
with k = 1, 2, 4 and 8 chunks (seed 0), and k = 4 again as the
baseline of the regression test. About 15 s."""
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

from pathlib import Path

from ch51.harness import run_experiment
from ch51.policy import correct, dataset, right_source, target

HERE = Path(__file__).parent
for k in (1, 2, 4, 8):
    e = run_experiment(target(k), dataset(),
                       [correct, right_source], name=f"k={k}")
    e.save(HERE / f"k{k}.json")
    if k == 4:
        e.save(HERE / "baseline.json")
    print(e.name, e.estimate("correct"))
