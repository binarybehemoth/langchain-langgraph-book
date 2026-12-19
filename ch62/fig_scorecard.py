"""Figure 62.2: the scorecards of the chain and the graph."""
import larch
from larch import plots
from larch.models import get_model

from ch18.rag import two_step
from ch62.docqa.evaluate import ORDER, scorecard
from ch62.docqa.graph import build

larch.reset()
model = get_model(seed=0)                 # as in s5_scorecard.py
graph = build(model)
cards = {"two-step chain": scorecard(two_step(model).invoke),
         "checked graph": scorecard(
             lambda q: graph.invoke({"question": q}))}
fig, ax = plots.fig(height=2.5)
plots.bars(ax, list(ORDER),
           {name: [card[k] for k in ORDER]
            for name, card in cards.items()},
           value_fmt="{:.0f}")
ax.set_ylabel("answers, of 80 questions")
print(plots.save(fig, "ch62-scorecard"))
for name, card in cards.items():
    print(name, [card[k] for k in ORDER])
