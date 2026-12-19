"""The memory tests again, with both protections taken out."""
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

import pytest

from ch59.designs import EMAIL
from ch63.desk.memory import Memory

typed_facts = Memory.profile


def summary(self, state, old) -> dict:  # what the visit was about
    said = [m.text for m in state["messages"]
            if m.type == "human"]
    return {**typed_facts(self, state, old), "summary": said[-1]}


def typed(self, state) -> str | None:    # the address they typed
    said = " ".join(m.text for m in state["messages"]
                    if m.type == "human")
    return next(iter(EMAIL.findall(said)), state.get("customer"))


Memory.profile, Memory.whose = summary, typed
pytest.main(["-q", "--no-header", "-p", "no:cacheprovider",
             "-p", "no:warnings", "--tb=no", "-rN",
             "tests/test_memory.py"])
