"""Calls and tokens per question, priced at two list prices."""
import larch
from larch.cost import Budget, cost
from larch.models import get_model

from ch18.rag import two_step
from ch62.docqa.evaluate import scorecard
from ch62.docqa.graph import build

PRICED = ("gpt-6-luna", "claude-opus-5-5")   # larch.cost.PRICES

larch.reset()
model = get_model(seed=0)                    # as in 62.5
chain, graph = two_step(model), build(model)
systems = {"chain": lambda q, c: chain.invoke(q, c),
           "graph": lambda q, c: graph.invoke({"question": q}, c)}
both = Budget()                              # no caps: they count
for name, ask in systems.items():
    tally = Budget()
    seen = {"callbacks": [tally, both]}
    card = scorecard(lambda q: ask(q, seen))
    per = {"input_tokens": tally.input_tokens / 80,
           "output_tokens": tally.output_tokens / 80}
    print(f"{name}: right {card['right']},",
          f"{tally.calls / 80:.2f} calls,",
          f"{per['input_tokens']:.0f} in,",
          f"{per['output_tokens']:.0f} out per question")
    for model_id in PRICED:
        usd = 1000 * cost(per, model_id)
        print(f"  {model_id:16} USD {usd:6.2f} per 1,000")
run = {"input_tokens": both.input_tokens,
       "output_tokens": both.output_tokens}
print("the 160 answers of 62.5:", ", ".join(
    f"USD {cost(run, m):.3f}" for m in PRICED))
