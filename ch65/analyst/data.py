"""The shop's data and a few files behind one guarded door."""
import csv
import sqlite3
from contextlib import closing
from pathlib import Path

READS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
         sqlite3.SQLITE_FUNCTION}
PRIVATE = {"card_last4"}      # columns that read as NULL
STEPS = 20_000_000            # about 0.2 s of work here


def rule(action, table, column, *_):
    if action == sqlite3.SQLITE_READ and column in PRIVATE:
        return sqlite3.SQLITE_IGNORE          # reads as NULL
    return sqlite3.SQLITE_OK if action in READS \
        else sqlite3.SQLITE_DENY


def select(con, sql: str, max_rows: int = 200):
    """Rows as dicts, and whether there were more than the cap."""
    cursor = con.execute(sql)
    if cursor.description is None:
        raise sqlite3.DatabaseError("not a SELECT statement")
    names = [column[0] for column in cursor.description]
    rows = cursor.fetchmany(max_rows + 1)
    return ([dict(zip(names, row)) for row in rows[:max_rows]],
            len(rows) > max_rows)


def open_data(shop, **files) -> sqlite3.Connection:
    """The shop as a read-only snapshot, CSV files as tables."""
    con = sqlite3.connect(":memory:", check_same_thread=False)
    con.execute("ATTACH DATABASE ':memory:' AS shop")
    uri = f"file:{Path(shop.path).as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as source:
        con.deserialize(source.serialize(), name="shop")
    taken = {n for n, in con.execute(
        "SELECT name FROM shop.sqlite_master")}
    for name, path in files.items():
        with open(path, newline="", encoding="utf-8") as f:
            head, *rows = list(csv.reader(f))
        if name in taken or not all(       # names go into SQL
                w.isidentifier() for w in (name, *head)):
            raise ValueError(f"{name}: not a plain, free name")
        types = ", ".join(f"{w} NUMERIC" for w in head)
        con.execute(f"CREATE TABLE {name} ({types})")
        con.executemany(f"INSERT INTO {name} VALUES"
                        f" ({', '.join('?' * len(head))})", rows)
    con.execute("PRAGMA query_only = on")
    con.set_authorizer(rule)
    con.set_progress_handler(lambda: 1, STEPS)
    return con


def schema(con) -> str:
    """What the model is told: every table's CREATE statement."""
    found, _ = select(con, "SELECT sql FROM sqlite_master"
                           " UNION ALL"
                           " SELECT sql FROM shop.sqlite_master")
    return "\n".join(row["sql"] for row in found if row["sql"])
