from collections import Counter

import larch
from larch.shop import gold, handbook
from larch.show import show

def tally(values):
    return ", ".join(f"{k} {n}" for k, n in
                     Counter(values).most_common())

larch.reset()
docs = handbook.load()
print(len(docs), "documents,", sum(d.words for d in docs),
      "words")
for field in ("category", "audience", "status"):
    show(f"{field}: " + tally(d.metadata[field] for d in docs))
a, b = (set(handbook.get(i).text.splitlines()) - {""}
        for i in ("hb-022", "hb-023"))
print(f"hb-022 and hb-023 share {len(a & b)} of {len(a)} lines")
show(f"{len(gold.questions)} gold questions: "
     + tally(q.type for q in gold.questions))
show(vars(gold.questions[0]))
