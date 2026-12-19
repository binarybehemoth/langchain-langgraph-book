"""The quarter's returns report, with a rule as the model."""
import json
import re

from larch.models import call

ASK = ("Write the report of every return and refund since "
       "September 1: one line per order.")
QUARTER = ("SELECT order_id FROM returns WHERE created_at >= "
           "'2026-09' UNION SELECT order_id FROM refunds "
           "WHERE created_at >= '2026-09'")
BATCH = 10                               # orders per subagent
SIZES = []                               # input tokens per call


def line(text):
    """One report line from a get_order result."""
    o = json.loads(text)
    return (f"{o['order_id']} {o['status']} "
            f"refunded {o['refunded']}")


def worker(said, got):
    """A subagent's task: look up each order, write one file."""
    ids = re.findall(r"LL-\d{5}", said)
    done = [r.text for r in got if r.name == "get_order"]
    if len(done) < len(ids):
        return call("get_order", order_id=ids[len(done)])
    path = re.search(r"/returns/\S+\.md", said).group()
    if not any(r.name == "write_file" for r in got):
        return call("write_file", file_path=path,
                    content="\n".join(map(line, done)) + "\n")
    return f"{path}: {len(done)} orders written."


def clerk(turn):
    """Look up every order of the quarter; delegate if it can."""
    SIZES.append(turn.input_tokens)
    said, got = turn.last_human, turn.tool_results
    if said.startswith("Look up"):       # running as a subagent
        return worker(said, got)
    if not got:                          # first: which orders?
        return call("run_sql", query=QUARTER)
    rows = json.loads(got[0].text)["rows"]
    ids = [r["order_id"] for r in rows]
    if "task" in turn.tool_names:        # a deep agent delegates
        sent = [r for r in got if r.name == "task"]
        k = len(sent) * BATCH
        if k < len(ids):
            part = f"/returns/part-{len(sent) + 1}.md"
            return call("task", subagent_type="general-purpose",
                        description=f"Look up orders "
                        f"{', '.join(ids[k:k + BATCH])} "
                        "and write "
                        f"one line per order to {part}.")
        return (f"Report done: {len(ids)} orders in "
                f"{len(sent)} files.")
    done = [r.text for r in got if r.name == "get_order"]
    if len(done) < len(ids):             # a plain agent loops on
        return call("get_order", order_id=ids[len(done)])
    return "Report:\n" + "\n".join(map(line, done))
