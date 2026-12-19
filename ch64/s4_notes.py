"""What a researcher leaves behind, and what the lead sees."""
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
from larch import tokens
from larch.models import get_model

from ch64.scout.agent import build
from ch64.scout.briefs import ASKED, WEEK
from ch64.scout.notes import notes_in, path_for

larch.reset()
scout = build(WEEK.lead(), model=get_model())    # lead: SCRIPTED
out = scout.invoke({"messages": [("user", WEEK.title)]},
                   {"recursion_limit": 40})
files = out["files"]
path = path_for(ASKED["q25"].question)           # one note
print(path)
for line in files[path]["content"].splitlines():
    print(fill(line, 66) if line else "")
pointers = [m.text for m in out["messages"] if m.type == "tool"
            and m.text.startswith(("answered", "open"))]
notes = notes_in(files)
print("the lead read", tokens.count("\n".join(pointers)),
      "tokens of results; the notes hold",
      tokens.count("\n".join(n.text() for n in notes.values())))
print("type of a file's content:",
      type(files[path]["content"]).__name__)
