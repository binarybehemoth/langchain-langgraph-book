import larch
from larch.models import scripted

from ch09.triage import Triage, TriageDict

larch.reset()
TICKET = "The Spark 2 igniter stopped clicking. Order LL-10423."
model = scripted(                          # one reply per call
    {"category": "defect", "urgency": "high",
     "order_id": "LL-10423"},
    {"category": "broken stove", "urgency": "high"},
    "That sounds like a defect to me.")
chain = model.with_structured_output(Triage)
print(repr(chain.invoke(TICKET)))
print("tool_choice sent:", model.last_turn.tool_choice)
loose = model.with_structured_output(TriageDict)
print(loose.invoke(TICKET))                 # nobody checked this
raw = model.with_structured_output(Triage, include_raw=True)
out = raw.invoke(TICKET)
print(out["parsed"], out["parsing_error"], repr(out["raw"].text))
