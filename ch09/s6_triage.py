from collections import Counter

import larch
from larch.bench import Rate
from larch.models import get_model
from larch.shop import gold

from ch09.triage import Triage

larch.reset()
tickets = gold.tickets[:40]
model = get_model(seed=0)           # simulated assistant, seed 0
chain = model.with_structured_output(Triage, include_raw=True)
outs = chain.batch([[("system", "Label this support ticket."),
                     ("user", t.text)] for t in tickets])

right, failed = Counter(), 0
for t, out in zip(tickets, outs):
    if (labels := out["parsed"]) is None:
        failed += 1
        continue
    truth = {"category": t.category, "urgency": t.urgency,
             "order_id": t.entities.get("order_id")}
    for field, value in truth.items():
        right[field] += getattr(labels, field) == value
for field in ("category", "urgency", "order_id"):
    print(f"{field:9}", Rate(right[field], len(tickets)))
used = sum(o["raw"].usage_metadata["input_tokens"] for o in outs)
print("failed:", failed, "| input tokens:", f"{used:,}")

QUEUES = {"delivery": "carrier desk", "refund": "payments",
          "defect": "payments", "return": "returns"}
routed = Counter(QUEUES.get(o["parsed"].category, "general")
                 for o in outs if o["parsed"])
print(dict(routed))
