"""An analyst agent: SQL fetches rows into the state, the small
interpreter computes on them, and the model sees previews only."""
import operator
import tempfile
import textwrap
from pathlib import Path
from typing import Annotated

from langchain.agents import AgentState, create_agent
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

import larch
from interpreter import run
from larch import shop, tokens
from larch.models import call, scripted
from larch.shop.services import ServiceError

BOX = Path(__file__).resolve().parents[3] / "build" / "scratch"
if BOX.is_dir():                   # the book's own tree: keep the
    tempfile.tempdir = str(BOX / "ch46")   # child's empty folder
    Path(tempfile.tempdir).mkdir(exist_ok=True)   # in scratch
larch.reset()


class Analyst(AgentState):
    tables: Annotated[dict, operator.or_]    # name -> rows


@tool
def query(sql: str, name: str, runtime: ToolRuntime) -> Command:
    """Run one SELECT on the shop's database and keep the rows
    as a table called name. Returns a preview, not the rows."""
    try:
        rows = shop.default().run_sql(sql)   # read-only (19.1)
    except ServiceError as e:
        return str(e)                # the model can fix its SQL
    note = f"{name}: {len(rows)} rows, e.g. {rows[:2]}"
    return Command(update={"tables": {name: rows}, "messages": [
        ToolMessage(note, tool_call_id=runtime.tool_call_id)]})


@tool
def python(code: str, runtime: ToolRuntime) -> str:
    """Run a little Python over the saved tables (each one a
    list of dicts under its name). No import, while or def;
    print what you need."""
    return run(code, runtime.state.get("tables", {}))


SQL = """SELECT p.category, substr(o.placed_at, 1, 7) AS month,
  ROUND(SUM(i.quantity * i.unit_price), 2) AS revenue
FROM orders o JOIN order_items i USING (order_id)
  JOIN products p USING (sku)
WHERE o.status NOT IN ('cancelled', 'returned')
  AND o.placed_at >= '2026-04' AND o.placed_at < '2026-10'
GROUP BY p.category, month"""
CODE = """q2, q3 = {}, {}
for r in sales:
    q = q3 if r['month'] >= '2026-07' else q2
    q[r['category']] = q.get(r['category'], 0) + r['revenue']
total = sum(q3.values())
for c in sorted(q3, key=lambda c: -q3[c])[:3]:
    print(f"{c}: USD {q3[c]:,.2f}, {q3[c] / total:.0%}, "
          f"{q3[c] / q2[c] - 1:+.0%} on Q2")"""
BAD = CODE.replace("q.get(r['category'], 0)", "q[r['category']]")
ANSWER = ("Tents: USD 32,149.00 in July to September, 28% of "
          "sales, +30% (canceled and returned orders left out).")
model = scripted(call("query", sql=SQL, name="sales"),
                 call("python", code=BAD),
                 call("python", code=CODE), ANSWER)
agent = create_agent(model, [query, python], state_schema=Analyst)
out = agent.invoke({"messages": [("user", "Which category "
                                  "earned most last quarter?")]})
for m in out["messages"][2:7:2]:      # the three tool results
    for line in m.text.strip().splitlines():
        print(textwrap.fill(line, 66))
rows = out["tables"]["sales"]
print(f"rows: {len(rows)}, {tokens.count(str(rows)):,} tokens; "
      f"preview: {tokens.count(out['messages'][2].text)} tokens")
