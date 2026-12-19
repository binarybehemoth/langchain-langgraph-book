"""What do the checks buy? 30 questions, five seeds, 3 levels."""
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

from ch65.analyst.agent import build
from ch65.analyst.data import open_data
from ch65.analyst.evaluate import scorecard, unchecked

larch.reset()
con = open_data(shop.open())
print(f"{'of 150':20}{'right':>7}{'declined':>10}{'wrong':>7}")
for skill in ("sim-weak", None, "sim-strong"):   # three levels
    for make in (unchecked, build):
        card = scorecard(lambda m: make(m, con), skill=skill)
        print(f"{skill or 'sim':11}{make.__name__:9}",
              f"{card['right']:6}{card['declined']:10}",
              f"{card['wrong']:6}")
