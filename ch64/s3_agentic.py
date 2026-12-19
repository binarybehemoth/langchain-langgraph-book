"""Companion to 64.3: the researcher as an agent with a search
tool. How often does it answer without searching?"""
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

from langchain.agents import create_agent

import larch
from larch.models import get_model
from larch.shop import gold
from larch.shop.tools import make_tools

PROMPT = ("Answer one question from the shop's handbook. Search"
          " it with search_handbook. Cite the source ids in square"
          " brackets. If the handbook does not say, say that you"
          " do not know.")
tools = make_tools(names=["search_handbook"])
for seed in range(3):                       # errs at its rates
    larch.reset()
    agent = create_agent(get_model(seed=seed), tools,
                         system_prompt=PROMPT)
    skipped = []
    for q in gold.questions:
        out = agent.invoke({"messages": [("user", q.question)]})
        if not any(c["name"] == "search_handbook"
                   for m in out["messages"] if m.type == "ai"
                   for c in m.tool_calls):
            skipped.append((q.id, out["messages"][-1].text))
    print(f"seed {seed}: {len(skipped)} of 80 never searched")
    for qid, text in skipped:
        print(f"  {qid} {text[:58]}")
