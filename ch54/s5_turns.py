"""Three look-ups: one per turn, or all three in one turn."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import larch
from larch import clock
from larch.models import call, scripted

from ch21.support_agent import build_agent

ORDER = {"order_id": "LL-12006"}
LOOKUPS = [call("get_order", **ORDER),
           call("track_shipment", **ORDER),
           call("search_handbook", query="parcel without a scan")]
ANSWER = "Your parcel has not been scanned for eight days."


def run(label, *turns):
    larch.reset()
    model = scripted(*turns, ANSWER)    # then the answer
    out = build_agent(model).invoke(
        {"messages": [("user", "Where is LL-12006?")]})
    used = sum(m.usage_metadata["input_tokens"]
               for m in out["messages"] if m.type == "ai")
    print(f"{label:12} {model.calls} model calls,"
          f" {used:6,} input tokens, {clock.elapsed():.1f} s")


run("one by one", *LOOKUPS)     # three turns of one call each
run("side by side", LOOKUPS)    # one turn of three calls
