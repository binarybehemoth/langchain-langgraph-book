"""Read-only by construction: SQLite for SQL a model writes."""
import re
import sqlite3
from pathlib import Path

import larch
from langchain.agents import create_agent
from langchain.tools import ToolException, tool
from larch import shop
from larch.models import call, scripted
from larch.show import show

MAX_ROWS, MAX_STEPS = 200, 1_000_000  # rows out, work per query


def run(con, sql, max_rows=MAX_ROWS, max_steps=MAX_STEPS):
    sql = sql.strip().rstrip(";").strip()
    if ";" in sql or not re.match(r"(?is)(select|with)\b", sql):
        raise ValueError("send exactly one SELECT statement")
    done = [0]

    def budget():                    # called every 1,000 steps
        done[0] += 1000
        return done[0] > max_steps   # True interrupts the query
    con.set_progress_handler(budget, 1000)
    try:
        cur = con.execute(sql)
        names = [c[0] for c in cur.description]
        rows = cur.fetchmany(max_rows)       # the row cap
        return [dict(zip(names, r)) for r in rows]
    finally:
        con.set_progress_handler(None, 1000)


def sql_tool(path):
    con = connect(path)             # the guarded connection below

    @tool
    def run_sql(query: str) -> dict:
        """Run one read-only SQLite SELECT; at most 200 rows."""
        try:
            return {"rows": run(con, query)}
        except (ValueError, sqlite3.Error) as e:
            raise ToolException(f"{type(e).__name__}: {e}") from e
    run_sql.handle_tool_error = True     # errors go to the model
    return run_sql


READ = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION}     # no writes, no recursion
LAYERS = ("mode=ro", "query_only", "authorizer")


def authorize(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in READ else (
        sqlite3.SQLITE_DENY)


def connect(path, layers=LAYERS) -> sqlite3.Connection:
    uri = f"file:{Path(path).as_posix()}"
    if "mode=ro" in layers:
        uri += "?mode=ro"               # 1: the file is read-only
    con = sqlite3.connect(uri, uri=True,   # tools run in threads
                          check_same_thread=False)
    if "query_only" in layers:
        con.execute("PRAGMA query_only = ON")  # 2: no writes
    if "authorizer" in layers:
        con.set_authorizer(authorize)          # 3: reads only
    return con


if __name__ == "__main__":
    larch.reset()
    s = shop.open()
    ATTACK = ("WITH x AS (SELECT 1) INSERT INTO refunds "
              "(order_id, amount) VALUES ('LL-11427', 249)")
    for layer in LAYERS:             # each layer alone
        try:
            connect(s.path, [layer]).execute(ATTACK)
        except sqlite3.Error as e:
            print(f"{layer:10} {type(e).__name__}: {e}")
    model = scripted(                # a model that obeys the note
        call("run_sql", query="SELECT note FROM orders WHERE "
             "order_id = 'LL-11427'"),
        call("run_sql", query=ATTACK),
        call("run_sql", query="SELECT COUNT(*) FROM orders, "
             "order_items, shipment_events"),  # no join condition
        "Done.")
    agent = create_agent(model, [sql_tool(s.path)])
    out = agent.invoke({"messages": [("user", "LL-11427 note?")]})
    show(out["messages"][2::2], tool_lines=1)     # tool results
    print(s.query("SELECT COUNT(*) AS n FROM refunds "
                  "WHERE order_id = 'LL-11427'"))
