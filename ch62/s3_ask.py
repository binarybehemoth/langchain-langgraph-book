"""Three questions through the answering graph, step by step."""
from textwrap import shorten

import larch
from larch.models import get_model
from larch.shop import gold

from ch62.docqa.graph import build

ASKED = {q.id: q.question for q in gold.questions}

larch.reset()
graph = build(get_model(seed=0))      # errs at documented rates
for qid in ("q29", "q08", "q44"):
    state = {"question": ASKED[qid]}
    for step in graph.stream(state, stream_mode="updates"):
        (node, update), = step.items()
        state |= update
        if node == "check" and update["problems"]:
            print(f"{qid} check:", "; ".join(update["problems"]))
    print(f"{qid} tries={state['tries']}",
          f"sources={state['sources']}")
    print("   ", shorten(state["answer"], 62, placeholder=" ..."))
