"""Prompt chaining with a gate: draft, check in code, polish."""
import re
import textwrap

import larch
from larch import shop
from larch.models import get_model
from larch.sim import say_date
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph

WRITE = "Write a short reply to the customer from the context."
POLISH = "Polish the reply. Keep every fact; fix what is asked."
TRACE = ("A parcel with no new scan for 5 business days gets a "
         "carrier trace, which takes up to 3 business days.")
PROMISE = re.compile(r"(will|should) arrive|within \d+ (business"
                     r" )?days|by \w+day", re.I)
model = get_model()                  # LARCH_MODEL: a real model

class Letter(TypedDict, total=False):
    order_id: str
    question: str
    facts: str
    draft: str
    problems: list[str]
    reply: str

def lookup(state: Letter) -> dict:           # code: the record
    t = shop.track_shipment(state["order_id"])
    scan, late = t["events"][-1], " and is late" * t["late"]
    return {"facts": f"Order {t['order_id']} shipped on "
            f"{say_date(t['shipped_at'])} with {t['carrier']}, "
            f"tracking number {t['tracking']}. It was due on "
            f"{say_date(t['eta'])}{late}. The last scan was in "
            f"{scan['location']} on {say_date(scan['time'])}. "
            + TRACE}

def ask(state: Letter, system: str, extra: str = "") -> str:
    user = (f"Context: {state['facts']}\n"
            f"Question: {state['question']}{extra}")
    return model.invoke([("system", system), ("user", user)]).text

def draft(state: Letter) -> dict:            # model: write
    return {"draft": ask(state, WRITE)}

def gate(state: Letter) -> dict:             # code: check
    t = shop.track_shipment(state["order_id"])
    text, problems = state["draft"], []
    for fact in (t["order_id"], t["tracking"]):
        if fact not in text:
            problems.append(f"name {fact}")
    if PROMISE.search(text):
        problems.append("promise no delivery date")
    if t["days_since_last_event"] >= 5 and "trace" not in text:
        problems.append("say what comes next: the carrier trace")
    return {"problems": problems}

def polish(state: Letter) -> dict:           # model: fix, tidy
    fix = "; ".join(state["problems"])
    return {"reply": ask(state, POLISH, fix and f" Also: {fix}.")}


graph = (StateGraph(Letter)
         .add_sequence([lookup, draft, gate, polish])
         .add_edge(START, "lookup").compile(name="letter"))


if __name__ == "__main__":
    larch.reset()
    out = graph.invoke({"order_id": "LL-12006", "question":
        "Where is my order LL-12006? It was due on November 27."})
    print("draft gate:", out["problems"])
    final = gate({**out, "draft": out["reply"]})  # plain function
    print(textwrap.fill(f"reply: {out['reply']}", 66))
    print("reply gate:", final["problems"] or "passed")
