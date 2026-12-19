"""Right, declined or wrong without notice: 30 gold questions."""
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

from collections import Counter

from langchain.agents import create_agent

from ch65.analyst import checks
from ch65.analyst.agent import PROMPT, SORRY
from ch65.analyst.data import schema
from ch65.analyst.tools import Work, make_tools
from larch.models import get_model
from larch.shop import gold


def unchecked(model, con):
    """The same tools without the rules and without Traced."""
    tools = make_tools(con, rules=lambda *_: [])
    return create_agent(model, tools, state_schema=Work,
                        system_prompt=PROMPT + schema(con))


def same(rows: list[dict], question) -> bool:
    """Execution accuracy (19.1): the gold query's rows, in its
    order if it has one."""
    def norm(table):
        out = [tuple(round(x, 2) if isinstance(x, float) else x
                     for x in row) for row in table]
        ordered = "order by" in question.sql.lower()
        return out if ordered else sorted(out, key=repr)
    return norm(r.values() for r in rows) == norm(question.rows)


def outcome(question, out: dict) -> str:
    text = out["messages"][-1].text
    if text.startswith(SORRY):
        return "declined"
    table = out["tables"].get("result")
    if table is None or checks.traced(text, out):
        return "wrong"        # no rows, or a number of no row
    return "right" if same(table["rows"], question) else "wrong"


def scorecard(make, seeds=range(5), skill=None) -> Counter:
    """make(model) builds the agent; skill None: LARCH_MODEL."""
    marks = Counter()
    for seed in seeds:
        agent = make(get_model(skill, seed=seed))
        for q in gold.sql_questions:
            ask = {"messages": [("human", q.question)]}
            marks[outcome(q, agent.invoke(ask))] += 1
    return marks
