"""Four passages or two whole sources: what should it read?"""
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

import larch
from larch import tokens
from larch.models import get_model
from larch.shop import gold

from ch16 import retrievers
from ch62.docqa import graph
from ch62.docqa.evaluate import ORDER, grade
from ch64.scout.evaluate import kind
from ch64.scout.researcher import reading

WAYS = {"passages": retrievers.best(4),    # what 62 shows
        "whole sources": reading()}        # search, then read
ask = gold.questions[20].question          # q21: warranty
for name, way in WAYS.items():
    print(f"{name}:", ", ".join(
        f"{d.metadata['doc_id']} {tokens.count(d.page_content)}"
        for d in way.invoke(ask)))
marks = {}
for name, way in WAYS.items():
    larch.reset()
    marks[name], read = Counter(), 0
    for seed in range(5):                  # errs at its rates
        qa = graph.build(get_model(seed=seed), way)
        for q in gold.questions:
            out = qa.invoke({"question": q.question})
            marks[name][grade(q, out)] += 1
            read += sum(tokens.count(d.page_content)
                        for d in out["documents"])
    k = Counter(kind(m) for m in marks[name].elements())
    print(f"{name:14} right {k['right']}  false {k['false']}",
          f" open {k['open']}  {read / 400:,.0f} tokens read")
print("of 400:", *WAYS, sep="  ")
for mark in ORDER:
    print(f"  {mark:18}", *(f"{marks[w][mark]:13}" for w in WAYS))
