"""Context rot, measured: one fact and one rule behind padding."""
import re

from langchain.messages import HumanMessage, SystemMessage
from larch import bench, tokens
from larch.models import get_model
from larch.shop import handbook

RULE = ("Answer only from the context. Cite the source ids in "
        "square brackets. If you do not know, say so.")
FACT = ("[hb-001] Items can be returned within 30 days of "
        "delivery. They must be unused and in their original "
        "packaging.")
OTHER = " ".join(re.sub(r"hb-\d{3}", "", d.text)   # other topics,
                 for d in handbook.load()         # ids removed
                 if d.metadata["category"] != "returns").split()
print("input tokens   cites source   states 30 days   (50 seeds)")
for words in (0, 2_500, 5_000, 10_000, 15_000, 20_000):
    asked = [SystemMessage(RULE), HumanMessage(
        "Earlier pages: " + " ".join(OTHER[:words])
        + f"\n\nContext:\n{FACT}\n\nQuestion: How long do I have "
        "to return an item?")]
    texts = [get_model(seed=s).invoke(asked).text
             for s in range(50)]
    rates = [bench.Rate(sum(x in t for t in texts), 50)
             for x in ("[hb-001]", "30 days")]
    print(f"{tokens.count_messages(asked):12,}", *(
        f"{r.k:6}/50 {r.interval[0]:4.0%}-{r.interval[1]:.0%}"
        for r in rates))
