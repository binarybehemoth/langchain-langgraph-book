"""Send: one worker per ticket, results collected by a reducer."""
import operator
import time
from collections import Counter
from typing import Annotated

from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph
from langgraph.types import Send
from larch.shop import gold

TICKETS = [{"id": t.ticket_id, "text": t.text}
           for t in gold.tickets]
WORDS = {"delivery": "parcel", "refund": "refund",
         "return": "return"}


def keyword(job: dict) -> str:
    """A keyword rule standing in for a classifier."""
    text = job["ticket"]["text"].lower()
    hits = [kind for kind, word in WORDS.items() if word in text]
    return hits[0] if hits else "other"

def report(state: dict) -> dict:
    counts = Counter(kind for _, kind in state["labels"])
    return {"report": str(dict(counts.most_common()))}


class Batch(TypedDict, total=False):
    tickets: list[dict]                  # known only at run time
    labels: Annotated[list[tuple[str, str]], operator.add]
    report: str

class Job(TypedDict):                    # what one worker sees
    ticket: dict

def fan_out(state: Batch) -> list[Send]:
    return [Send("label", {"ticket": t})  # one task per ticket
            for t in state["tickets"]]

def label(job: Job) -> dict:
    time.sleep(0.3)                      # stands for a model call
    return {"labels": [(job["ticket"]["id"], keyword(job))]}

def build(worker=label, checkpointer=None):
    builder = StateGraph(Batch).add_node("label", worker)
    builder.add_node(report).add_edge("label", "report")
    builder.add_conditional_edges(START, fan_out, ["label"])
    return builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    for config in ({}, {"max_concurrency": 2}):
        start = time.perf_counter()
        out = build().invoke({"tickets": TICKETS[:8]}, config)
        wall = time.perf_counter() - start
        print(config or "no limit", f"8 tickets in {wall:.1f} s")
    print(out["report"])
    print("no tickets:", build().invoke({"tickets": []}))
