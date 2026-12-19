"""Who may read what: a filter from the caller, in the store."""
import larch
from larch.models import get_model
from larch.show import show

from ch14.split import body
from ch15.index import handbook_store
from ch16.retrievers import DenseRetriever

RULE = ("Answer only from the context and cite the source ids. "
        "If you do not know, say so. Answer in one sentence.")
SEES = {"customer": {"public"}, "staff": {"public", "internal"}}

def access(role: str):          # from the login, not the model
    def allowed(doc) -> bool:
        m = doc.metadata
        return m["audience"] in SEES[role] and (
            role == "staff" or m["status"] == "current")
    return allowed

store = handbook_store()           # the index of 15.7, shared
question = ("I gave you my order number and email but you say "
            "they don't match. What happens now?")
for f in (None, access("customer")):    # unfiltered, a customer
    hits = DenseRetriever(store=store, filter=f).invoke(question)
    lines = [f"[{h.metadata['doc_id']}] {body(h)}" for h in hits]
    prompt = RULE + "\nContext:\n" + "\n".join(lines)
    larch.reset()
    reply = get_model(seed=0).invoke([("system", prompt),
                                      ("human", question)])
    print(*(h.metadata["audience"] for h in hits))
    show(reply)
