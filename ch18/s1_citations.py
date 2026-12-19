from textwrap import shorten

import larch
from larch.show import show

from ch16.retrievers import best, hybrid
from ch18.rag import two_step

larch.reset()
question = "Is there a restocking fee on opened electronics?"
for retriever in (hybrid(), best()):     # all versions, current
    a = two_step(retriever=retriever).invoke(question)
    seen = {d.metadata["doc_id"] for d in a["documents"]}
    ok = bool(a["sources"]) and set(a["sources"]) <= seen
    print(a["sources"], "cited and seen:", ok)
    show(shorten(a["answer"], 120, placeholder=" ..."))
