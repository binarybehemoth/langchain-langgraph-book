"""The triage job: the 400 tickets labeled in batches."""
from operator import or_
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from larch import shop
from larch.models import get_model

BATCH = 40                                  # tickets per step
ROW = "SELECT subject, body FROM tickets WHERE ticket_id = ?"


class Triage(BaseModel):
    """Labels of one support ticket."""
    category: Literal["account", "defect", "delivery", "loyalty",
                      "other", "product", "refund", "return"]
    urgency: Literal["low", "normal", "high", "urgent"]


class Job(TypedDict):
    ids: list[str]                          # the work list
    done: Annotated[dict[str, dict], or_]   # ticket id -> labels
    failed: Annotated[dict[str, str], or_]  # ticket id -> reason


def work(state: Job) -> dict:
    """One batch per step, so one checkpoint per batch."""
    model = get_model(seed=0).with_structured_output(
        Triage, include_raw=True)
    seen = state["done"] | state["failed"]
    todo = [i for i in state["ids"] if i not in seen]
    done, failed = {}, {}
    for ticket_id in todo[:BATCH]:
        row = shop.default().query(ROW, ticket_id)[0]
        reply = model.invoke(f"{row['subject']}\n\n{row['body']}")
        if reply["parsed"]:
            done[ticket_id] = reply["parsed"].model_dump()
        else:                               # outside the enum
            failed[ticket_id] = "invalid answer"
    return {"done": done, "failed": failed}


def more(state: Job) -> Literal["work", "__end__"]:
    left = len(state["ids"]) - len(state["done"]) - len(
        state["failed"])
    return "work" if left else END


def plan(state: Job) -> dict:
    rows = shop.default().query(
        "SELECT ticket_id FROM tickets ORDER BY ticket_id")
    return {"ids": [r["ticket_id"] for r in rows],
            "done": {}, "failed": {}}


g = StateGraph(Job)
g.add_node("plan", plan)
g.add_node("work", work)
g.add_edge(START, "plan")
g.add_edge("plan", "work")
g.add_conditional_edges("work", more)
triage = g.compile(name="triage")
