"""The lab asks back: pause here, resume its thread there."""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.pregel.remote import RemoteGraph
from langgraph.types import Command, interrupt

from ch47.local_server import local_server

URL = "http://127.0.0.1:21482"
lab = RemoteGraph("lab", url=URL, api_key=None)


class Claim(TypedDict, total=False):
    sku: str
    fault: str
    case: str                     # the thread at the lab
    question: str
    verdict: str


def at_lab(state: Claim) -> dict:
    return {"configurable": {"thread_id": state["case"]}}

def read(out: dict) -> dict:      # a question, or the verdict
    if "__interrupt__" in out:
        return {"question": out["__interrupt__"][0]["value"]}
    return {"question": "", "verdict": out["verdict"]}

def open_case(state: Claim) -> dict:
    return {"case": lab.sync_client.threads.create()["thread_id"]}

def ask_lab(state: Claim) -> dict:
    case = {"sku": state["sku"], "fault": state["fault"]}
    return read(lab.invoke(case, at_lab(state)))

def ask_person(state: Claim) -> dict:
    answer = interrupt(state["question"])   # the pause is here
    return read(lab.invoke(Command(resume=answer), at_lab(state)))

def route(state: Claim) -> str:
    return "ask_person" if state["question"] else END


builder = StateGraph(Claim)
for node in (open_case, ask_lab, ask_person):
    builder.add_node(node)
builder.add_edge(START, "open_case")
builder.add_edge("open_case", "ask_lab")
for node in ("ask_lab", "ask_person"):
    builder.add_conditional_edges(node, route,
                                  ["ask_person", END])
claims = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "claim-1"}}
with local_server({"lab": "ch48/lab.py:lab"}, port=21482):
    out = claims.invoke({"sku": "STV-3310", "fault": "unknown"},
                        config, version="v2")
    print("lab asks:", out.interrupts[0].value)
    out = claims.invoke(Command(resume="the igniter is cracked"),
                        config)
    print("verdict:", out["verdict"])
    history = lab.get_state_history(at_lab(out))
    print("lab's steps:", [s.next for s in history][::-1])
    cases = lab.sync_client.threads.search()
    print("cases at the lab:", len(cases))
