from textwrap import shorten

import larch
from larch.models import get_model, scripted
from larch.shop import gold
from larch.show import table

from ch18.measure import score
from ch18.rag import graded, two_step

larch.reset()
Q = {q.id: q for q in gold.questions}
for qid, query in (("q46", "carbon monoxide poisoning symptoms "
                    "fresh air"), ("q79", "military discount")):
    question = Q[qid].question                    # steady model
    before = two_step().invoke(question)
    after = graded(rewriter=scripted(query)).invoke(question)
    for name, a in (("two-step", before), ("graded", after)):
        calls = a["usage"]["model_calls"]
        print(f"{qid} {name}, {calls} call(s):",
              shorten(a["answer"], 32, placeholder=" ..."))

model, rows = get_model(seed=0), []     # errs at documented rates
for t in (None, 0.4, 0.5, 0.6):
    rag = graded(model, threshold=t) if t else two_step(model)
    m = score(rag)                       # the 80 gold questions
    rows.append([t or "none", m["no call, right"],
                 m["no call, wrong"], m["facts"]])
table(rows, ["threshold", "refused: unanswerable", "answerable",
             "facts stated"])
