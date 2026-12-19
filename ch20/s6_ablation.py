import larch
from larch.models import get_model
from larch.show import table

from ch14.split import handbook_chunks as H
from ch15.index import handbook_store
from ch16.measure import QUESTIONS, measure
from ch16.retrievers import (DenseRetriever, HybridRetriever,
                             KeywordRetriever, current)
from ch18.rag import two_step
from ch20.metrics import evaluate

SEED = 0


def system(chunks, parts=("keyword", "dense"), k=4, old=False):
    """Hybrid search over the current chunks, built afresh."""
    cs = [c for c in chunks if old or current(c)]
    make = {"keyword": lambda: KeywordRetriever(chunks=cs, k=20),
            "dense": lambda: DenseRetriever(
                store=handbook_store(chunks=cs), k=20)}
    return HybridRetriever(parts=[make[p]() for p in parts], k=k)


SETTINGS = {"full system": (H(), {}),
            "no header line": (H(context=False), {}),
            "chunks of 200": (H(200, 25), {}),
            "keyword only": (H(), {"parts": ["keyword"]}),
            "dense only": (H(), {"parts": ["dense"]}),
            "all versions": (H(), {"old": True}),
            "k = 1": (H(), {"k": 1}),
            "k = 8": (H(), {"k": 8})}
larch.reset()
rows, full = [], None
for name, (chunks, kw) in SETTINGS.items():
    r, k = system(chunks, **kw), kw.get("k", 4)
    answers = two_step(get_model(seed=SEED), r, k=k).batch(
        [q.question for q in QUESTIONS])
    said = [a["answer"].lower() for a in answers]
    right = {q.id for q, s in zip(QUESTIONS, said)
             if all(f.lower() in s for f in q.facts)}
    full = full or right                    # the first row
    e, m = evaluate(r, k=k), measure(r, k)  # 20.2 and 16.8
    rows.append([name, e["recall"], m["fact"], m["stale"],
                 m["tokens"], len(right), len(full - right),
                 len(right - full)])
table(rows, ["setting", "recall", "fact", "stale", "tokens",
             "right", "lost", "won"], floatfmt=".3f")
