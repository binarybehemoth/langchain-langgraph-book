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

import pytest

from ch51.harness import Experiment, run_experiment
from ch51.policy import correct, dataset, target

BASELINE = Path(__file__).with_name("baseline.json")    # k = 4
FLOOR, TOLERANCE = 0.55, 0.03


def test_policy_answers_hold():
    k = int(os.environ.get("CHUNKS", 4))        # the change
    new = run_experiment(target(k), dataset(), [correct],
                         name=f"k={k}")
    score = new.estimate("correct")
    c = new.compare(Experiment.load(BASELINE), "correct")
    print(f"\n{new.name}: {score}\nchange: {c.diff}, "
          f"{c.better} up, {c.worse} down")
    if score.high < FLOOR:               # shown to be too low
        pytest.fail(f"below the floor of {FLOOR}")
    if c.diff.high < 0:                  # shown to be worse
        pytest.fail("worse than the baseline")
    if c.diff.mean < -TOLERANCE:         # perhaps worse
        print(f"::warning::down {-c.diff.mean:.1%}, not shown")


if __name__ == "__main__":
    from ch49.check import check
    check(__file__)
