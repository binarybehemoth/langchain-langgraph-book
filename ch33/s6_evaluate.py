"""Evaluator and optimizer: rewrite the letter until it passes."""
import larch
from langgraph.graph import END, START, StateGraph

from ch33.s6_chain import WRITE, Letter, ask, gate, lookup

LIMIT = {"email": "", "sms": " Answer in at most 2 sentences."}

class Loop(Letter, total=False):
    channel: str                          # email or sms
    rounds: int

def write(state: Loop) -> dict:           # the optimizer
    fix = "; ".join(state.get("problems", []))
    system = WRITE + LIMIT[state["channel"]]
    return {"draft": ask(state, system, fix and f" Also: {fix}."),
            "rounds": state.get("rounds", 0) + 1}

def verdict(state: Loop) -> str:          # gate: the evaluator
    if not state["problems"]:
        return "send"
    return "person" if state["rounds"] >= 3 else "write"

builder = StateGraph(Loop).add_sequence([lookup, write, gate])
builder.add_edge(START, "lookup")
builder.add_conditional_edges("gate", verdict, {
    "send": END, "person": END, "write": "write"})
graph = builder.compile()

if __name__ == "__main__":
    QUESTION = ("Where is my order LL-12006? "
                "It was due on November 27.")
    for channel in LIMIT:
        larch.reset()
        out = graph.invoke({"order_id": "LL-12006",
                            "channel": channel,
                            "question": QUESTION})
        left = "; ".join(out["problems"]) or "nothing left"
        rounds, end = out["rounds"], verdict(out)
        print(f"{channel:5} {rounds} drafts -> {end}: {left}")
