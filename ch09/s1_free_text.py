import re

import larch
from larch.models import scripted

larch.reset()
model = scripted(                       # three replies, in order
    "Category: delivery. Urgency: high.",
    "This one is about a delivery, and it is urgent.",
    "**Category** - Delivery (high urgency)")
PATTERN = re.compile(r"Category: (\w+)")
for _ in range(3):
    reply = model.invoke("Classify: LL-12006 is stuck").content
    found = PATTERN.search(reply)
    print(found.group(1) if found else None, "<-", reply)
