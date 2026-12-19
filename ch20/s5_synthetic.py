from collections import defaultdict

from larch.shop.gold import Question
from larch.show import table

from ch14.split import handbook_chunks
from ch16.retrievers import dense, hybrid, keyword
from ch20.metrics import evaluate

where = defaultdict(set)                    # heading -> documents
for c in handbook_chunks(current_only=True):
    where[c.metadata["section"]].add(c.metadata["doc_id"])
heads = [Question("syn", "synthetic", "What does the handbook "
                  f"say about {s.lower()}?", "", tuple(d), ())
         for s, d in where.items() if s and len(d) == 1]
print(len(heads), "like:", heads[3].question)
makers = {"keyword": keyword, "dense": dense, "hybrid": hybrid}
table([[name] + [evaluate(make(), qs)["recall"]
                 for qs in (None, heads)]     # None: the gold set
       for name, make in makers.items()],
      ["recall@4", "gold, 72", "headings, 252"], floatfmt=".3f")
