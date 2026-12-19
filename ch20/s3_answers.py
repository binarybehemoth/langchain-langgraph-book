import random
import re

import larch
from langchain_core.runnables import RunnableLambda
from larch.models import get_model
from larch.shop import gold, handbook
from larch.show import table

from ch14.split import body, handbook_chunks
from ch16.measure import QUESTIONS          # the 72 answerable
from ch16.retrievers import best
from ch18.rag import CITE, two_step

SEED = 0
CHUNKS = handbook_chunks()                  # the 432 of 14.5
GOLD = {q.question: q.doc_ids for q in gold.questions}


def grounded(answer: str, docs) -> list[bool]:
    """Per sentence: are 60% of its words in one chunk?"""
    bags = [set(handbook.tokenize(body(d))) for d in docs]
    text = CITE.sub("", answer).replace("**", "")
    sents = [set(handbook.tokenize(s))
             for s in re.split(r"(?<=[.!?])\s+", text)]
    return [any(len(s & b) >= 0.6 * len(s) for b in bags)
            for s in sents if len(s) > 2]


CONTEXTS = {                    # floor, the system, ceiling
    "random 4": lambda q: random.Random(q).sample(CHUNKS, 4),
    "best(4)": best(4).invoke,
    "gold docs": lambda q: [c for c in CHUNKS
                            if c.metadata["doc_id"] in GOLD[q]]}

larch.reset()
rows = []
for name, pick in CONTEXTS.items():
    chain = two_step(get_model(seed=SEED), RunnableLambda(pick),
                     k=99)                  # pick sets the number
    facts = cites = right = 0
    checks = []
    for q in QUESTIONS:
        a = chain.invoke(q.question)
        said = a["answer"].lower()
        facts += all(f.lower() in said for f in q.facts)
        cites += len(a["sources"])
        right += len(set(a["sources"]) & set(q.doc_ids))
        if not a["abstained"]:
            checks += grounded(a["answer"], a["documents"])
    rows.append([name, f"{facts} of 72", f"{right} of {cites}",
                 f"{sum(checks)} of {len(checks)}"])
table(rows, ["context", "facts", "citations", "grounded"])
