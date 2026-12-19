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

from ch51.harness import estimate, run_experiment, sign_test
from ch51.policy import correct, dataset, target

runs = {k: run_experiment(target(k), dataset(), [correct],
                          name=f"k={k}") for k in (2, 4, 8)}
for k, e in runs.items():
    print(f"k={k}: {e.estimate('correct')},"
          f" {e.estimate('tokens').mean:,.0f} tokens")
for k in (2, 8):
    c = runs[k].compare(runs[4], "correct")
    print(f"k={k}-4: {c.diff}, {c.better} up, {c.worse} down,"
          f" p={c.p:.2f}")
for won, lost in ((5, 8), (4, 10), (1, 13)):    # counts of 20.6
    d = [1] * won + [-1] * lost + [0] * (72 - won - lost)
    print(f"{won} up, {lost:2} down: {estimate(d)},"
          f" p={sign_test(won, lost):.3f}")
