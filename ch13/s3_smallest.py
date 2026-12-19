import larch
from larch.models import get_model
from larch.shop import handbook
from larch.show import show

RULE = ("Answer only from the context and cite the source ids. "
        "If you do not know, say so. Answer in one sentence.")

def answer(model, question, k=3):
    hits = handbook.search(question, k=k)              # retrieve
    context = "\n".join(f"[{h['id']}] {h['snippet']}"
                        for h in hits)
    messages = [("system", RULE + "\nContext:\n" + context),
                ("human", question)]                   # augment
    return hits, model.invoke(messages)                # generate

if __name__ == "__main__":
    larch.reset()
    model = get_model()                # steady: no random errors
    for question in ("How many days do I have to return an item?",
                     "What is your return policy?"):
        hits, reply = answer(model, question)
        print([(h["id"], h["score"]) for h in hits])
        show(reply, usage=True)
