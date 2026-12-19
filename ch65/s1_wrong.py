"""Two questions, to the tools without checks and to the analyst."""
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
from larch.models import get_model

from ch65.analyst.agent import build, shown
from ch65.analyst.data import open_data
from ch65.analyst.evaluate import unchecked
from ch65.quarter import ASK

larch.reset()
con = open_data(shop.open())          # the shop, read-only (65.2)
for make in (unchecked, build):       # no checks, then checks
    agent = make(get_model(seed=0), con)    # errs at known rates
    print(f"== {make.__name__}")
    for ask in ("How many orders included a fuel canister?", ASK):
        out = agent.invoke({"messages": [("human", ask)]})
        print(shown(out))
