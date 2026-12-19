"""A check without an end: the same stubborn model, sent back
without a limit and with rounds=2 (companion file of 65.5)."""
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
from larch import shop
from larch.models import scripted

from ch65.analyst.agent import build
from ch65.analyst.data import open_data
from ch65.quarter import ASK

larch.reset()
con = open_data(shop.open())
for rounds in (10**9, 2):                 # no end, then an end
    liar = scripted("It was 41,000.", loop=True)
    agent = build(liar, con, rounds=rounds)
    try:
        out = agent.invoke({"messages": [("human", ASK)]})
        print(f"rounds={rounds}: {liar.calls} calls,",
              out["messages"][-1].text[:40])
    except Exception as error:            # what ends it instead
        print(f"rounds={rounds:,}: {liar.calls} calls,",
              type(error).__name__)
