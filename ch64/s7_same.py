"""Companion to 64.7: the graph of 62 alone on the same 40
questions and seeds. Does the deep agent change any grade?"""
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
from larch.models import get_model

from ch16 import retrievers
from ch62.docqa import graph
from ch62.docqa.evaluate import ORDER, grade
from ch64.scout.briefs import ASKED, BRIEFS
from ch64.scout.researcher import reading

ids = [i for brief in BRIEFS for i in brief.ids]
for name, way in (("passages", retrievers.best(4)),
                  ("whole sources", reading())):
    larch.reset()
    marks = Counter()
    for seed in range(5):
        qa = graph.build(get_model(seed=seed), way)
        for i in ids:
            out = qa.invoke({"question": ASKED[i].question})
            marks[grade(ASKED[i], out)] += 1
    print(f"{name:14}", [marks[k] for k in ORDER])
