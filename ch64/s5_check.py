"""A scripted edit garbles one number. Does the report ship?"""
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

from textwrap import fill

import larch
from larch.models import call, get_model

from ch64.scout.agent import REPORT, build
from ch64.scout.briefs import WEEK

larch.reset()
polish = call("edit_file", file_path=REPORT,   # SCRIPTED edit
              old_string="USD 42.05", new_string="USD 45.00")
again = call("write_report", title=WEEK.title)
lead = WEEK.lead(polish, "The report is ready.", again)
scout = build(lead, model=get_model())
out = scout.invoke({"messages": [("user", WEEK.title)]},
                   {"recursion_limit": 40})
for m in out["messages"][9:]:
    who = {"ai": "script", "tool": "tool"}.get(m.type, m.name)
    calls = [c["name"] for c in getattr(m, "tool_calls", [])]
    text = fill(m.text, 58, subsequent_indent=" " * 8)
    print(f"{who:7}", calls or text)
report = out["files"][REPORT]["content"]
print("42.05 in the report:", "USD 42.05" in report)
