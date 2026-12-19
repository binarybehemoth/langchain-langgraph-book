"""Grade answers against the gold questions; count the grades."""
from collections import Counter

from ch51.policy import states
from larch.shop import gold

ORDER = ("right", "unsupported", "wrong", "invented",
         "abstained (right)", "abstained (lost)")


def grade(question, answer: dict) -> str:
    """One of ORDER; answer holds answer, sources, abstained."""
    if question.type == "unanswerable":
        return ("abstained (right)" if answer["abstained"]
                else "invented")
    if answer["abstained"]:
        return "abstained (lost)"
    text = answer["answer"]
    if not all(states(text, fact) for fact in question.facts):
        return "wrong"
    if set(answer["sources"]) & set(question.doc_ids):
        return "right"
    return "unsupported"


def scorecard(ask, questions=None) -> Counter:
    """ask(text) returns a dict: answer, sources, abstained."""
    return Counter(grade(q, ask(q.question))
                   for q in questions or gold.questions)
