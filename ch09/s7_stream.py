import larch
from larch.models import scripted

from ch09.triage import Triage, TriageDict

larch.reset()
DATA = {"category": "delivery", "urgency": "high",
        "order_id": "LL-12006"}
for schema in (TriageDict, Triage):
    chain = scripted(DATA).with_structured_output(schema)
    parts = list(chain.stream("Parcel LL-12006 stuck for 8 days"))
    sizes = [sum(v is not None for v in dict(p).values())
             for p in parts]
    print(schema.__name__, len(parts), "parts, fields:", sizes)
print("first:", repr(parts[0]))
