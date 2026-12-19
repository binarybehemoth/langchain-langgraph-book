"""Eight briefs, five seeds: what do 40 reports get right?"""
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

import larch
from larch.cost import cost

from ch16 import retrievers
from ch62.docqa.evaluate import ORDER
from ch64.scout.briefs import BRIEFS
from ch64.scout.evaluate import scorecard

PRICED = ("larch-sim-1", "gpt-6-luna", "claude-opus-5-5")
cards = {}
for name, reads in (("passages", retrievers.best(4)),
                    ("whole sources", None)):
    larch.reset()
    cards[name] = scorecard(retriever=reads)  # lead: SCRIPTED
a, b = cards.values()
print(f"{len(BRIEFS)} briefs x 5 seeds   passages  whole sources")
for key in ORDER:
    print(f"{key:22}{a[key]:9}{b[key]:15}")
print("a report:")
print(f"  {'model calls':20}{a['calls']:9.2f}{b['calls']:15.2f}")
for key in ("input_tokens", "output_tokens"):
    print(f"  {key:20}{a[key]:9,.0f}{b[key]:15,.0f}")
for model_id in PRICED:                      # list prices of
    print(f"  USD {model_id:16}",            # December 15, 2026
          f"{cost(a, model_id):8.4f}{cost(b, model_id):15.4f}")
for name, card in cards.items():
    for key in sorted(k for k in card if "seed" in k):
        print(f"breaks a requirement ({name}): {key}")
    late = sum(k.startswith("unchecked") for k in card)
    print(f"{name}: {late} of 40 reports end with a failed check")
