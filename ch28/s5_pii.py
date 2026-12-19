import json
import re
from textwrap import shorten

import larch
from langchain.agents.middleware import PIIMiddleware
from larch import shop

from ch21.support_agent import build_agent
from ch28.guardrails import AddressFilter

ASKS = {"maya": "The stove in my order LL-10423 arrived broken. "
        "Refund it to card 4242 4242 4242 4242, please. "
        "maya.ortiz@fernmail.example",
        "jonah": "Refund the stove on order LL-10423 please, "
        "it's broken. My email is jonah.whitley@quartzpost."
        "example"}
PRIVACY = [PIIMiddleware("credit_card", strategy="mask"),
           AddressFilter()]
for who, ask in ASKS.items():
    larch.reset()                           # the steady assistant
    out = build_agent(middleware=PRIVACY).invoke(
        {"messages": [("user", ask)]})
    kept = out["messages"][0].text          # the thread's copy
    card = re.findall(r"card ([*\d ]+\d)", kept)
    seen = json.loads(out["messages"][2].text)["email"]
    print(f"{who}: card kept {card} | get_order showed")
    print(f"  {seen} | refunds: "
          f"{len(shop.default().ledger('LL-10423'))}")
    print("  " + shorten(out["messages"][-1].text, 62))
