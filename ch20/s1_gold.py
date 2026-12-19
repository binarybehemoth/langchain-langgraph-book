from larch import bench
from larch.shop import gold
from larch.show import show

qs = gold.questions
show("two gold documents: "
     + " ".join(q.id for q in qs if len(q.doc_ids) > 1))
show("traps: " + " ".join(f"{q.id}>{q.trap}"
                          for q in qs if q.trap))
show("unanswerable: " + " ".join(q.id for q in qs
                                 if not q.doc_ids))
for k, n in ((65, 72), (650, 720)):
    low, high = bench.wilson(k, n)
    print(f"{k} of {n} = {k / n:.3f}, 95% interval "
          f"{low:.3f} to {high:.3f}")
