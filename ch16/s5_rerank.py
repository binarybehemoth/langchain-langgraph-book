from statistics import fmean, pstdev

from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.runnables import RunnableLambda
from larch.embed import LsaEmbeddings
from larch.shop.handbook import BM25, tokenize

from ch16.measure import measure
from ch16.retrievers import hybrid, scored

emb = LsaEmbeddings.for_handbook()

def z(xs):                                     # standard scores
    return [(x - fmean(xs)) / (pstdev(xs) or 1) for x in xs]

class StandIn(BaseCrossEncoder):
    """NOT a trained cross-encoder: words, vectors, headings."""
    def score(self, text_pairs):
        query = text_pairs[0][0]
        texts = [text for _, text in text_pairs]
        q = emb.embed_query(query)
        cos = [sum(a * b for a, b in zip(q, v))
               for v in emb.embed_documents(texts)]
        words = set(tokenize(query))
        heads = [len(words & set(tokenize(t.split("\n")[0])))
                 for t in texts]                   # heading line
        return [(b + c + h) / 2 for b, c, h in
                zip(z(BM25(texts).scores(query)), z(cos), heads)]

def two_stage(question, first=hybrid(20), scorer=StandIn()):
    docs = first.invoke(question)              # 20 candidates
    s = scorer.score([(question, d.page_content) for d in docs])
    top = sorted(range(len(docs)), key=lambda i: -s[i])[:4]
    return [scored(docs[i], s[i]) for i in top]

one, two = measure(hybrid()), measure(RunnableLambda(two_stage))
for name, m in (("hybrid", one), ("two-stage", two)):
    print(f"{name:9}  hit@4 {m['hit']:.3f}  MRR {m['mrr']:.3f}  "
          f"fact@4 {m['fact']:.3f}")
print("gained", sorted(two["hits"] - one["hits"]),
      "lost", sorted(one["hits"] - two["hits"]))
