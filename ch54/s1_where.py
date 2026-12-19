"""Where the input tokens of one answer go."""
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
from langchain_core.messages import SystemMessage
from larch import tokens
from larch.cost import cost
from larch.models import get_model
from larch.shop.tools import SUPPORT

from ch21.support_agent import PROMPT, build_agent

QUESTION = ("Where is my order LL-12006?"
            " sofia.brandt@mailhaven.example")
larch.reset()
messages = build_agent(get_model()).invoke(
    {"messages": [("user", QUESTION)]})["messages"]

every_call = {"tool schemas": tokens.count_tools(SUPPORT),
              "system prompt": tokens.count_message(
                  SystemMessage(PROMPT))}
names = {"human": "the question", "tool": "tool results",
         "ai": "the model's own calls"}
sent = dict.fromkeys([*every_call, *names.values()], 0)
bill = {"input_tokens": 0, "output_tokens": 0}
for i, m in enumerate(messages):
    if m.type == "ai":          # one model call: what went in?
        for part, n in every_call.items():
            sent[part] += n     # sent again with every call
        for earlier in messages[:i]:
            n = tokens.count_message(earlier)
            sent[names[earlier.type]] += n
        for key in bill:
            bill[key] += m.usage_metadata[key]
total = sum(sent.values())
assert total == bill["input_tokens"]    # nothing is missing
for part, n in sorted(sent.items(), key=lambda kv: -kv[1]):
    print(f"{part:22} {n:6,}  {n / total:4.0%}")
usd = cost(bill, "claude-sonnet-5-5")     # PRICES of 2026-12-15
print(f"{bill['output_tokens']} out, USD {usd:.4f} at Sonnet 5.5")
