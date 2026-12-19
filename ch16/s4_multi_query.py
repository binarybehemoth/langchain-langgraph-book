import larch
from larch.models import scripted

from ch16.retrievers import hybrid, rrf

larch.reset()
CASES = {                     # question -> what the model writes
    "What is your return policy?":               # S4, as in 13.3
        "return window in days\nreturn shipping fee\n"
        "when is the refund paid",
    "Do you ship fuel canisters to Canada, and what does "
    "express delivery cost?":                    # two parts
        "Which items cannot be shipped internationally?\n"
        "What does express shipping cost?"}
model = scripted(*CASES.values())       # stands in for a model
search = hybrid(8)
for question in CASES:
    prompt = ("Write search queries, one per line, that together "
              "cover this question: " + question)
    queries = model.invoke(prompt).text.splitlines()
    rankings = [search.invoke(q) for q in queries]
    print(question[:50])
    print("  plain", [d.id for d in search.invoke(question)[:4]])
    print("  fused", [d.id for d in rrf(rankings, k=4)])
