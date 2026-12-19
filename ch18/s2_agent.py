from collections import Counter

import larch
from langchain.agents import create_agent
from larch.models import get_model
from larch.shop import gold
from larch.show import show

from ch18.rag import SYSTEM, agentic, search_tool

larch.reset()
agent = create_agent(get_model(), [search_tool()],
                     system_prompt=SYSTEM)       # steady model
q29 = gold.questions[28].question
out = agent.invoke({"messages": [("human", q29)]})
_, result, reply = out["messages"][1:]    # call, tool, answer
print(result.name, "->", result.content[:42], "...")
print("artifact:", [d.id for d in result.artifact])
show(reply)

rag = agentic(get_model(seed=0))        # errs at documented rates
skipped = Counter()
for q in gold.questions:
    answer = rag.invoke(q.question)
    if not answer["documents"]:         # it never searched
        skipped[answer["answer"][:45]] += 1
print("searched for", 80 - skipped.total(), "of 80; the others:")
for text, n in skipped.most_common(4):
    print(f"{n:3d} x {text}")
