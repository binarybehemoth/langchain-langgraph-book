"""A first graph: a ticket is classified, then answered."""
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph


class Ticket(TypedDict):          # 1. the state
    text: str                     # the customer's message
    label: str                    # written by classify
    reply: str                    # written by answer


def classify(state: Ticket) -> dict:     # 2. the nodes
    words = state["text"].lower()        # a rule, no model
    label = "refund" if "refund" in words else "other"
    return {"label": label}              # only what changed


def answer(state: Ticket) -> dict:
    desk = {"refund": "The refund desk", "other": "An agent"}
    return {"reply": f"{desk[state['label']]} will reply today."}


builder = StateGraph(Ticket)
builder.add_node("classify", classify)
builder.add_node("answer", answer)
builder.add_edge(START, "classify")      # 3. the edges
builder.add_edge("classify", "answer")
builder.add_edge("answer", END)
graph = builder.compile()                # 4. compile

if __name__ == "__main__":
    out = graph.invoke({"text": "My stove in LL-10423 is broken. "
                                "Refund please."})
    for key, value in out.items():
        print(f"{key:6} {value}")
