"""What the analyst can do: ask the data, compute, draw."""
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

import json
import operator
import sqlite3
from typing import Annotated

from langchain.agents import AgentState
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from ch46 import interpreter
from ch65.analyst import checks
from ch65.analyst.data import select
from larch import plots

FILE = re.compile("[^a-z0-9]+")
FAILED = ("refused", "error", "stopped", "(no output")


class Work(AgentState):
    tables: Annotated[dict, operator.or_]    # name -> sql, rows
    printed: Annotated[list, operator.add]   # what python printed
    charts: Annotated[list, operator.add]    # files drawn


def make_tools(con, folder=None, rules=checks.form):
    def reply(runtime, text, status="success", **update):
        note = ToolMessage(text, status=status,
                           tool_call_id=runtime.tool_call_id)
        return Command(update={**update, "messages": [note]})

    @tool
    def run_sql(query: str, runtime: ToolRuntime,
                name: str = "result", asks: str = "",
                parts_of: str = "") -> Command:
        """Run one SELECT on the shop's data and keep the rows as
        the table `name`. asks: the question this query answers,
        in words. parts_of: for a breakdown, the name of a kept
        one-number table that its last column must add up to."""
        state = runtime.state
        asks = asks or state["messages"][0].text
        try:
            rows, more = select(con, query)
            found = rules(asks, rows, more)
            if parts_of:
                whole = state["tables"][parts_of]["rows"]
                found += checks.adds_up(rows, whole)
        except (sqlite3.Error, LookupError, TypeError) as error:
            found = [f"{type(error).__name__}: {error}"]
        if found:
            return reply(runtime, "not kept: " + "; ".join(found),
                         "error")
        seen = json.dumps({"rows": rows[:12], "kept_as": name,
                           "row_count": len(rows)})
        table = {"sql": query, "asks": asks, "rows": rows}
        return reply(runtime, seen, tables={name: table})

    @tool
    def python(code: str, runtime: ToolRuntime) -> Command:
        """Run a little Python. Every kept table is a variable: a
        list of dicts. No imports, no while, no def. Print what
        you want to use: only printed numbers may be reported."""
        data = {name: table["rows"] for name, table
                in runtime.state["tables"].items()}
        out = interpreter.run(code, data)     # 46.4's sandbox
        if out.startswith(FAILED):
            return reply(runtime, out, "error")
        return reply(runtime, out, printed=[out])

    @tool
    def chart(table: str, title: str,
              runtime: ToolRuntime) -> Command:
        """Draw a kept table as bars: its first column names the
        bars, its last column gives their heights."""
        kept = runtime.state["tables"].get(table)
        if kept is None:
            return reply(runtime, f"no table {table}", "error")
        rows = [list(row.values()) for row in kept["rows"]]
        fig, ax = plots.fig()
        plots.bars(ax, [str(row[0]) for row in rows],
                   [row[-1] for row in rows], hatch=False)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=60)
        name = "ch65-" + FILE.sub("-", table.lower())
        path = plots.save(fig, name, folder)
        return reply(runtime, f"drawn: {path.name}",
                     charts=[path.as_posix()])

    return [run_sql, python, chart]
