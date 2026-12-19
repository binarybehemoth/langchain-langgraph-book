"""The first version of the check, measured on right answers."""
import larch
from larch.models import get_model
from larch.shop import gold

from ch14.split import body
from ch18.rag import two_step
from ch62.docqa import cite
from ch62.docqa.evaluate import grade


def first(documents) -> dict[str, str]:    # the first version
    return {d.metadata["doc_id"]: body(d) for d in documents}


larch.reset()
chain = two_step(get_model(seed=0))        # the chain of 18.1
answers = [(q, chain.invoke(q.question)) for q in gold.questions]
right = [(q, a) for q, a in answers if grade(q, a) == "right"]
for version in (first, cite.passages):
    cite.passages = version                # swap one function
    flagged = [(q.id, found[0]) for q, a in right if (
        found := cite.problems(a["answer"], a["documents"],
                               q.question))]
    print(f"{version.__name__}: {len(flagged)} of {len(right)}",
          "right answers flagged")
    for qid, problem in flagged[:2]:
        print(f"  {qid}: {problem}")
