"""The check alone: its verdicts on the chain's graded answers."""
from collections import Counter

import larch
from larch.models import get_model
from larch.shop import gold

from ch18.rag import two_step
from ch62.docqa.cite import passages, problems
from ch62.docqa.evaluate import grade
from ch51.policy import states

larch.reset()
chain = two_step(get_model(seed=0))        # no check inside
table, seen = Counter(), {}
for q in gold.questions:
    a = chain.invoke(q.question)
    if a["abstained"]:
        continue                           # nothing to check
    found = problems(a["answer"], a["documents"], q.question)
    kind = grade(q, a), "flagged" if found else "passed"
    table[kind] += 1
    seen.setdefault(kind, []).append((q, a, found))
for kind in ("right", "unsupported", "wrong", "invented"):
    print(f"{kind:12} passed {table[kind, 'passed']:2}",
          f"  flagged {table[kind, 'flagged']:2}")
print("first problem of each flagged answer:", Counter(
    p[0] for k, rows in seen.items() if k[1] == "flagged"
    for _, _, p in rows))
for q, a, _ in seen[("unsupported", "passed")]:
    text = " ".join(passages(a["documents"])[i]
                    for i in a["sources"])
    print(f"  {q.id} cites {a['sources']}, gold {q.doc_ids},",
          "facts in it:", all(states(text, f) for f in q.facts))
q, a, _ = seen[("wrong", "passed")][2]
print(f"  e.g. {q.id}: {a['answer']}  facts: {q.facts}")
