"""A queue of runs in a table, and a worker that can die."""
import json
import sqlite3

LEASE = 30.0        # seconds a worker may stay silent

CLAIM = """
update runs set status = 'running', until = :now + :lease
where id = (
    select id from runs as r
    where status in ('pending', 'running') and until <= :now
      and not exists (select 1 from runs
          where thread = r.thread and id < r.id
            and status in ('pending', 'running'))
    order by id limit 1)
returning id, thread, input"""


def work(queue, graph, now: float) -> str:
    """Do one run; finish what another worker left half done."""
    job = queue.claim(now)
    if job is None:
        return "nothing to do"
    run, thread, value = job
    config = {"configurable": {"thread_id": thread}}
    begun = graph.get_state(config).next      # a crashed run
    out = graph.invoke(None if begun else json.loads(value),
                       config, durability="sync", version="v2")
    queue.finish(run, "waiting" if out.interrupts else "done")
    return f"run {run}: " + ("continued" if begun else "started")


class RunQueue:
    """Runs in order of arrival, one per thread at a time."""

    def __init__(self, path: str) -> None:
        self.db = sqlite3.connect(path, isolation_level=None,
                                  check_same_thread=False)
        self.db.execute(
            "create table if not exists runs (id integer primary"
            " key, thread text, input text, until real default 0,"
            " status text default 'pending')")

    def put(self, thread: str, value: dict) -> int:
        return self.db.execute(
            "insert into runs (thread, input) values (?, ?)",
            (thread, json.dumps(value))).lastrowid

    def claim(self, now: float) -> tuple | None:
        """The oldest free run, or one whose worker went silent;
        one statement, so two workers never get the same row."""
        return self.db.execute(
            CLAIM, {"now": now, "lease": LEASE}).fetchone()

    def finish(self, run: int, status: str) -> None:
        self.db.execute("update runs set status = ? where id = ?",
                        (status, run))

    def statuses(self) -> dict:
        rows = self.db.execute("select id, status from runs")
        return dict(rows)

    def close(self) -> None:
        self.db.close()
