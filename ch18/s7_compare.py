import larch
from langchain_core.runnables import RunnableLambda
from larch.models import get_model
from larch.shop import gold
from larch.show import table

from ch14.split import handbook_chunks
from ch16.retrievers import best
from ch18.measure import score
from ch18.rag import agentic, graded, two_step

CHUNKS = handbook_chunks()
GOLD = {q.question: q.doc_ids for q in gold.questions}


def gold_document(question):          # perfect search: a ceiling
    return [c for c in CHUNKS if c.metadata["doc_id"] in
            GOLD[question]] or best(4).invoke(question)


larch.reset()
model = get_model(seed=0)               # errs at documented rates
rows = []
ceiling = two_step(model, RunnableLambda(gold_document), k=99)
for name, rag in (("two-step", two_step(model)),
                  ("agentic", agentic(model)),
                  ("graded 0.4", graded(model)),
                  ("gold document", ceiling)):
    m = score(rag)
    rows.append([name, m["calls"], m["in"], m["out"], m["facts"],
                 f"{m['no, right']} / {m['no, wrong']}", m["s"]])
table(rows, ["design", "calls", "in", "out", "facts",
             "no: right / wrong", "s"])
