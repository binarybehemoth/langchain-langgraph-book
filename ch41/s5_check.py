"""Three graphs of earlier chapters on both engines."""
import operator
from typing import Annotated

from typing_extensions import TypedDict

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from larch import shop
from larch.models import scripted
from s5_engine import Graph


class Ticket(TypedDict, total=False):          # 31.1
    text: str
    label: str
    reply: str

def classify(state):
    refund = "refund" in state["text"].lower()
    return {"label": "refund" if refund else "other"}

def answer(state):
    desk = {"refund": "The refund desk", "other": "An agent"}
    return {"reply": f"{desk[state['label']]} will reply today."}


class Answer(TypedDict, total=False):          # 32.3.1
    question: str
    found: Annotated[list[str], operator.add]

class Plain(TypedDict, total=False):           # 32.1
    question: str
    found: list[str]

def read_order(state):
    t = shop.track_shipment("LL-12006")
    return {"found": [f"LL-12006 {t['status']}"]}

def read_policy(state):
    hit = shop.search_handbook("parcel no scan late", k=1)[0]
    return {"found": [f"{hit['id']} {hit['title']}"]}


class Note(TypedDict, total=False):            # 33.3
    draft: str
    ok: bool

model = scripted("Your parcel is on its way.",
                 "Your parcel is on its way.",
                 "It was last scanned in Salt Lake City.")

def write(state):
    return {"draft": model.invoke("Write to Sofia Brandt.").text}

def check(state):
    return {"ok": "Salt Lake City" in state["draft"]}

def again(state):
    return END if state["ok"] else "write"


def ticket(b):
    b.add_node("classify", classify)
    b.add_node("answer", answer)
    b.add_edge(START, "classify")
    b.add_edge("classify", "answer")
    return b

def fan_out(b):
    b.add_node("read_order", read_order)
    b.add_node("read_policy", read_policy)
    b.add_edge(START, "read_order")
    b.add_edge(START, "read_policy")
    return b

def short(out) -> str:
    """The result in a few words: one key, or the error."""
    if isinstance(out, Exception):
        return f"{type(out).__name__}: {str(out).split('.')[0]}"
    key = next(k for k in ("reply", "found", "ok") if k in out)
    value = out[key]
    if key == "found":
        value = ", ".join(item.split()[0] for item in value)
    return f"{key}: {value}"

def loop(b):                                   # as in 33.3
    b.add_node("write", write)
    b.add_node("check", check)
    b.add_edge(START, "write")
    b.add_edge("write", "check")
    b.add_conditional_edges("check", again, ["write", END])
    return b

def on_toy(wire, schema, data, limit):
    engine = wire(Graph(schema)).compile()
    try:
        out = engine.run(data, limit=limit)
    except Exception as e:
        out = e
    return short(out), engine.step, model.calls

def on_langgraph(wire, schema, data, limit):
    saver = InMemorySaver()
    graph = wire(StateGraph(schema)).compile(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "t"},
           "recursion_limit": limit}
    try:
        out = graph.invoke(data, cfg)
    except Exception as e:
        out = e
    steps = saver.get_tuple(cfg).metadata["step"]
    return short(out), steps, model.calls

print(f"{'graph':18}{'steps':>5}  agree  result")
for label, wire, schema, limit, data in [
        ("ticket (31.1)", ticket, Ticket, 25,
         {"text": "Do you ship to Canada?"}),
        ("fan-out (32.3.1)", fan_out, Answer, 25, {}),
        ("plain key (32.1)", fan_out, Plain, 25, {}),
        ("loop, limit 7", loop, Note, 7, {}),
        ("loop, limit 6", loop, Note, 6, {})]:
    larch.reset()                   # rewinds the scripted model
    toy = on_toy(wire, schema, data, limit)
    larch.reset()
    agree = toy == on_langgraph(wire, schema, data, limit)
    result, steps, calls = toy
    if "Error" in result:
        result = result.split(":")[0]           # the class only
    drafts = f", {calls} drafts" if calls else ""
    print(f"{label:18}{steps:5}  {'yes' if agree else 'NO':5}"
          f"  {result}{drafts}")

engine = ticket(Graph(Ticket)).compile()
engine.run({"text": "Refund please."})
for saved in engine.history:       # one checkpoint per step
    due = engine.load(saved).plan()            # what runs next
    print("step", saved["step"], "| values:",
          sorted(saved["values"]), "| next:", due)
out = engine.load(engine.history[1]).run()      # resume at step 1
print("resumed from step 1:", out["reply"])
