"""Companion to 64.5: edits the report's check does NOT see."""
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
from larch.models import call, get_model

from ch64.scout.agent import REPORT, build
from ch64.scout.briefs import WEEK

EDITS = [("USD 42.05", "USD 49.00"),      # the pot's price, hb-006
         ("USD 42.05", "USD 45.00"),      # in no source: caught
         ("1 year", "3 years")]           # a 3 stands in hb-014
for old, new in EDITS:
    larch.reset()
    edit = call("edit_file", file_path=REPORT,   # SCRIPTED edit
                old_string=old, new_string=new)
    lead = WEEK.lead(edit, "The report is ready.",
                     call("write_report", title=WEEK.title))
    out = build(lead, model=get_model()).invoke(
        {"messages": [("user", WEEK.title)]},
        {"recursion_limit": 40})
    sent = [m for m in out["messages"] if m.name == "checker"]
    report = out["files"][REPORT]["content"]
    print(f"{old} -> {new}: checker messages {len(sent)},",
          f"edit shipped {new in report}")
