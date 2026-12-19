import larch
from larch.models import get_model
from larch.shop import gold, handbook
from larch.show import show

from ch13.s3_smallest import answer      # the system of 13.3

larch.reset()
question = "Is there a restocking fee on opened electronics?"
hits, reply = answer(get_model(seed=0), question, k=2)
for h in hits:
    print(h["id"], h["status"], h["updated"], h["score"])
show(reply)

answerable = [g for g in gold.questions if g.doc_ids]
traps = sum(1 for g in answerable if g.trap)
for k in (1, 4, 8):
    found = stale = 0
    for g in answerable:
        ids = [h["id"] for h in handbook.search(g.question, k=k)]
        found += any(i in g.doc_ids for i in ids)
        stale += g.trap in ids
    print(f"k={k}: gold document found for {found} of "
          f"{len(answerable)}, trap retrieved for {stale} of "
          f"{traps}")
