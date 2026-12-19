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

from collections import Counter

from ch51.judge import grade
from ch51.policy import correct, dataset, target


def prefer(q, first, second, ref, margin=0.05):   # 1, 2 or 0
    gap = grade(q, first, ref).score - grade(q, second, ref).score
    return 0 if abs(gap) < margin else 1 if gap > 0 else 2


four, two, tally = target(4), target(2), Counter()
for e in dataset():
    q, ref = e["inputs"]["question"], e["outputs"]["answer"]
    a, b = four(e["inputs"]), two(e["inputs"])
    once = prefer(q, a["answer"], b["answer"], ref)
    again = (0, 2, 1)[prefer(q, b["answer"], a["answer"], ref)]
    x, y = correct(a, e["outputs"]), correct(b, e["outputs"])
    tally[once if once == again else -1,   # -1: order decided
          0 if x == y else 1 if x else 2] += 1
for j in (1, 2, 0, -1):     # judge: k=4, k=2, no difference, flip
    print(j, [tally[j, f] for f in (1, 2, 0)])    # facts, same
