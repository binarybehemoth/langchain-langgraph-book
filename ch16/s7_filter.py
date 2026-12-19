from langchain_core.runnables import RunnableLambda as Fn
from larch.shop import handbook
from larch.sim import router_model

from ch16.measure import QUESTIONS, measure
from ch16.retrievers import DenseRetriever, dense

category = {d.id: d.metadata["category"] for d in handbook.load()}
router = router_model(sorted(set(category.values())))
truth = {q.question: category[q.doc_ids[0]] for q in QUESTIONS}
guess = {q: router.invoke(q).text for q in truth}  # one label
print("guessed right:", sum(guess[q] == truth[q] for q in truth))

def in_category(pick):                 # a hard filter on a label
    return Fn(lambda q: DenseRetriever(
        store=dense().store, filter=lambda d:
        d.metadata["category"] == pick[q]).invoke(q))

for name, pick in (("no", None), ("guessed", guess),
                   ("true", truth)):
    r = in_category(pick) if pick else dense()
    print(f"dense, {name} category filter: hit@4 "
          f"{measure(r)['hit']:.3f}")
