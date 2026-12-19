"""Progress from a long node, and what happens without a reader."""
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph
from langgraph.types import StreamWriter
from larch.shop import gold
from larch.sim import classify


class Triage(TypedDict):
    tickets: list
    labels: list[str]


def triage(state: Triage, writer: StreamWriter) -> dict:
    labels, total = [], len(state["tickets"])
    for n, ticket in enumerate(state["tickets"], 1):
        labels.append(classify(ticket.text)[0])   # the slow part
        writer({"done": n, "of": total})          # progress
    return {"labels": labels}

graph = (StateGraph(Triage).add_node(triage)
         .add_edge(START, "triage").compile())
job = {"tickets": gold.tickets[:8]}
seen = []
for part in graph.stream(job, stream_mode=["custom", "updates"],
                         version="v2"):
    match part:
        case {"type": "custom", "data": {"done": n, "of": total}}:
            seen.append(f"{n}/{total}")
        case {"type": "updates", "data": {"triage": update}}:
            seen.append(f"then {len(update['labels'])} labels")
print(" ".join(seen))
print("invoke:", graph.invoke(job)["labels"][:3], "...")
