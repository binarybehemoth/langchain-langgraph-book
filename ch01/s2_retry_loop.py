import json

import larch
from larch.models import scripted

larch.reset()
model = scripted(                   # the replies, in order
    "Sure! This looks like a defect, and it is fairly urgent.",
    '{"category": "defect", "urgency": "high",}',
    '{"category": "defect", "urgency": "high",'
    ' "order_id": "LL-10423"}')
CATEGORIES = {"delivery", "return", "refund", "defect",
              "product", "account", "loyalty", "other"}
prompt = ("Classify this ticket. Reply with JSON only, keys: "
          "category, urgency, order_id.\n\nTicket: Spark 2 "
          "igniter stopped clicking. Order LL-10423.")

for attempt in range(1, 4):
    text = model.invoke(prompt).content
    try:
        data = json.loads(text)
        if data.get("category") not in CATEGORIES:
            raise ValueError("unknown category")
        break
    except ValueError as e:         # JSONDecodeError is one too
        print(f"attempt {attempt}: {getattr(e, 'msg', e)}")
        prompt += f"\n\nYour reply was invalid ({e}). JSON only."
else:
    raise RuntimeError("no valid reply after 3 attempts")
print(f"attempt {attempt}: valid")
print(data)
print("model calls:", model.calls)
