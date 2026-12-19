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

from larch.bench import wilson

from ch51.judge import grade
from ch51.policy import correct, dataset, target

cases = []                    # (example, answer, label): 144
for k in (1, 4):
    answer = target(k)
    for e in dataset():
        if e["outputs"]["facts"]:        # the 72 with an answer
            out = answer(e["inputs"])
            cases.append((e, out["answer"],
                          correct(out, e["outputs"])))
labels = [label for *_, label in cases]
print(f"{len(cases)} answers, {sum(labels)} right by the facts")


def judged(strictness: float, extra: str = "") -> list:
    return [grade(e["inputs"]["question"], answer + extra,
                  e["outputs"]["answer"], strictness=strictness)
            for e, answer, _ in cases]


FRIENDLY = (" Thank you for shopping with us. We are always happy"
            " to help, so please contact our friendly team if"
            " anything else comes up.")


def kappa(said: list[bool], truth: list[bool]) -> float:
    n = len(truth)                      # agreement beyond chance
    seen = sum(s == t for s, t in zip(said, truth)) / n
    p, q = sum(said) / n, sum(truth) / n
    chance = p * q + (1 - p) * (1 - q)
    return (seen - chance) / (1 - chance)


for strictness in (0.2, 0.5, 0.8):         # a row of the table
    said = [g.passed for g in judged(strictness)]
    nice = [g.passed for g in judged(strictness, FRIENDLY)]
    pairs = list(zip(said, labels))
    same = sum(s == t for s, t in pairs)
    low, high = wilson(same, len(pairs))
    print(strictness, same, f"{low:.2f}-{high:.2f}",
          f"{kappa(said, labels):.2f}",
          sum(s > t for s, t in pairs),       # wrong, passed
          sum(s < t for s, t in pairs),       # right, failed
          sum(b > a for a, b in zip(said, nice)))   # now passed

score = [g.score for g in judged(0.5)]
odd, even = range(1, len(cases), 2), range(0, len(cases), 2)


def fit(part, cut: float) -> float:
    return kappa([score[i] >= cut for i in part],
                 [labels[i] for i in part])


cut = max((c / 20 for c in range(1, 20)),
          key=lambda c: fit(odd, c))      # best on one half
print(f"cut {cut:.2f}, chosen on half: kappa {fit(odd, cut):.2f}"
      f" there, {fit(even, cut):.2f} on the other half")
