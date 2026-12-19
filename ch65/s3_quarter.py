"""One question, worked: what the analyst did, step by step."""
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

from ch65.quarter import worked

larch.reset()
with TemporaryDirectory() as folder:      # the chart goes here
    out = worked(folder)                  # the script of quarter
for m in out["messages"][1:]:
    for call in getattr(m, "tool_calls", []):
        args = call["args"]
        print(">", call["name"], args.get("asks")
              or args.get("title") or "")
    lines = m.text.splitlines()
    for line in lines[:4 if m.type == "tool" else 1]:
        print(f"  {m.type:5} {line[:56]}")
