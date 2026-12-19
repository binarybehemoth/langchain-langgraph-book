"""Four strategies for personal data in the input (23.7)."""
import larch
from langchain.agents.middleware import (
    PIIDetectionError, PIIMiddleware)
from larch.models import scripted

from ch21.support_agent import build_agent

S2 = {"messages": [("user", "The stove in my order LL-10423 "
                    "arrived broken. Refund please. "
                    "maya.ortiz@fernmail.example")]}
TEXT = "Me: maya.ortiz@fernmail.example, 4242 4242 4242 4242"

for strategy in ("redact", "mask", "hash", "block"):
    larch.reset()
    model = scripted("OK.")
    agent = build_agent(model, middleware=[
        PIIMiddleware("email", strategy=strategy),
        PIIMiddleware("credit_card", strategy=strategy)])
    try:
        agent.invoke({"messages": [("user", TEXT)]})
        print(f"{strategy:6}", model.last_turn.last_human)
    except PIIDetectionError as e:
        print(f"{strategy:6}", type(e).__name__, e.pii_type,
              [m["value"] for m in e.matches])

larch.reset()                        # the simulated assistant
out = build_agent(middleware=[PIIMiddleware("email")]).invoke(S2)
print("sim:", out["messages"][-1].text[:60])
