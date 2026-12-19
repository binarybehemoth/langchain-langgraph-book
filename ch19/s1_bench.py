"""Execution accuracy: the agent's rows against the gold rows."""
import json
from collections import Counter

import larch
from langchain.agents import create_agent
from larch import shop
from larch.models import get_model
from larch.shop import gold
from larch.shop.tools import make_tools

larch.reset()
s = shop.open()
PROMPT = "Use run_sql.\n" + shop.db.SCHEMA    # all 14 tables
agent = create_agent(get_model(seed=0),  # errs at known rates
                     make_tools(s, names=["run_sql"]),
                     system_prompt=PROMPT)


def outcome(q, messages):
    good = [m.content for m in messages
            if m.type == "tool" and m.status == "success"]
    if not good:
        return "no rows"
    rows = [tuple(r.values())
            for r in json.loads(good[-1])["rows"]]
    loose = "ORDER BY" not in q.sql   # then any order will do
    same = sorted(rows) == sorted(q.rows)
    ok = rows == list(q.rows) or loose and same
    return "right" if ok else "wrong rows"


tally = Counter()
for q in gold.sql_questions:
    msgs = agent.invoke({"messages": [("user", q.question)]})
    tally[outcome(q, msgs["messages"])] += 1
print(dict(tally))
print(q.question, "| gold:", q.rows)        # the last one, sql30
print("sent:", msgs["messages"][1].tool_calls[0]["args"]["query"])
print("said:", msgs["messages"][-1].text)
