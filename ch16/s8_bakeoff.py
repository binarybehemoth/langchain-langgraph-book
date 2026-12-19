from larch.show import table

from ch16.measure import QUESTIONS, measure
from ch16.retrievers import best, dense, hybrid, keyword

rows = []
for name, make in (("keyword", keyword), ("dense", dense),
                   ("hybrid", hybrid)):
    for current in (False, True):
        m = measure(make(current_only=current))
        rows.append([name + ", current" * current, m["hit"],
                     m["fact"], m["stale"], m["tokens"]])
for k in (1, 2, 8):
    m = measure(best(k), k=k)
    rows.append([f"best({k})", m["hit"], m["fact"], m["stale"],
                 m["tokens"]])
table(rows, ["retriever (k=4)", "hit@k", "fact@k", "stale",
             "tokens"], floatfmt=".3f")
hits = measure(best())["hits"]
print("missed:", [q.id for q in QUESTIONS if q.id not in hits])
