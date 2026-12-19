from larch.show import table

from ch16.measure import QUESTIONS, measure
from ch16.retrievers import (HybridRetriever, dense, hybrid,
                             keyword)

out, hits = [], {}
for name, retriever in [
        ("keyword", keyword()), ("dense", dense()),
        ("hybrid", hybrid()),
        ("hybrid 2:1", HybridRetriever(
            parts=[keyword(20), dense(20)], weights=[2, 1]))]:
    m = measure(retriever)
    hits[name] = m["hits"]
    out.append([name, m["hit"], m["fact"], m["mrr"], m["tokens"]])
table(out, ["retriever", "hit@4", "fact@4", "MRR", "tokens"],
      floatfmt=".3f")
kw, de = hits["keyword"], hits["dense"]
print("only keyword", len(kw - de), "only dense", len(de - kw),
      "neither", len(QUESTIONS) - len(kw | de))
