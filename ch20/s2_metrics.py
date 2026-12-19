from larch.show import table

from ch16.retrievers import best, dense, hybrid, keyword
from ch20.metrics import evaluate, ndcg_at_k

print(round(ndcg_at_k(["hb-002", "hb-001", "hb-058", "hb-020"],
                      {"hb-001", "hb-020"}, k=4), 3))
rows = []
for name, make in (("keyword", keyword), ("dense", dense),
                   ("hybrid", hybrid), ("best", best)):
    m = evaluate(make())                    # 72 questions, k = 4
    rows.append([name, m["recall"], m["mrr"], m["ndcg"],
                 m["stale"]])
table(rows, ["retriever", "recall@4", "MRR", "nDCG@4", "stale"],
      floatfmt=".3f")
