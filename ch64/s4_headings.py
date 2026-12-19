"""Companion to 64.4: answers drawn from whole sources that begin
with a Markdown heading, and what one does to a report."""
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

from deepagents.backends.utils import create_file_data

import larch
from larch.models import get_model
from larch.shop import gold

from ch62.docqa import graph
from ch64.scout.notes import Note, path_for
from ch64.scout.report import assemble, check, sections
from ch64.scout.researcher import reading

larch.reset()
first = []
for seed in range(5):
    qa = graph.build(get_model(seed=seed), reading())
    for q in gold.questions:
        out = qa.invoke({"question": q.question})
        if out["answer"].lstrip().startswith("#"):
            read = [d.metadata["doc_id"] for d in out["documents"]]
            first.append((q.id, seed, out["answer"], read))
print(f"{len(first)} of 400 answers begin with '#':",
      sorted({qid for qid, *_ in first}))
qid, seed, answer, read = first[0]
ask = next(q.question for q in gold.questions if q.id == qid)
note = Note(ask, answer, read)              # NOT flattened
files = {path_for(ask): create_file_data(note.text())}
report = assemble("Warranty", [ask], files)
print(f"{qid}, seed {seed}:", answer[:48])
print("sections:", [s[:30] for s in sections(report)])
print("check:", [p[34:] for p in check(report, [ask], files)])
