"""Run a RAG design over the gold questions (Chapter 18)."""
from collections import Counter

from larch.shop import gold


def score(rag, questions=None) -> Counter:
    """Counts over the questions; calls, in, out, s: means."""
    questions = questions or gold.questions
    t = Counter()
    for q in questions:
        a = rag.invoke(q.question)
        t.update(a["usage"], seconds=a["seconds"])
        kind = "wrong" if q.doc_ids else "right"   # to refuse
        t[f"no, {kind}"] += a["abstained"]
        t[f"no call, {kind}"] += not a["usage"]["model_calls"]
        said = a["answer"].lower()
        t["facts"] += bool(q.facts) and all(
            f.lower() in said for f in q.facts)
    n = len(questions)
    t["calls"], t["s"] = t["model_calls"] / n, t["seconds"] / n
    t["in"] = t["input_tokens"] // n
    t["out"] = t["output_tokens"] // n
    return t
