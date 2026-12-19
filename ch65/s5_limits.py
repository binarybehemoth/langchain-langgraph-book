"""What the checks see, and what they cannot see."""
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

from tempfile import TemporaryDirectory

import larch
from larch import shop
from larch.shop import gold

from ch65.analyst import checks
from ch65.analyst.data import open_data, select
from ch65.quarter import ANSWER, worked

larch.reset()
con = open_data(shop.open())
doubts = [q.id for q in gold.sql_questions
          if checks.form(q.question, *select(con, q.sql))]
print("doubts about the 30 gold results:", doubts or "none")
with TemporaryDirectory() as folder:
    out = worked(folder, slips=False)           # the run of 65.3
for slip, answer in (("Lights", ANSWER.replace("Tents", "Lights")),
                     ("15%", ANSWER.replace("28%", "15%")),
                     ("27%", ANSWER.replace("28%", "27%"))):
    print(f"{slip:7}", checks.traced(answer, out) or "passes")
