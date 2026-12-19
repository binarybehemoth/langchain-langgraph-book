"""A conditional edge sends each ticket to one of two desks."""
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph


class Ticket(TypedDict):
    text: str
    label: str
    reply: str


def classify(state: Ticket) -> dict:
    words = state["text"].lower()
    label = "refund" if "refund" in words else "other"
    return {"label": label}


DESKS = {"refund": "refund_desk", "other": "general_desk"}
REPLIES = {"refund_desk": "Refund desk: we check it today.",
           "general_desk": "Support: we reply within a day."}

def route(state: Ticket) -> str:          # reads the state and
    return state["label"]                 # names the way to go

def build(router, path_map=None):
    builder = StateGraph(Ticket).add_node(classify)
    for desk, reply in REPLIES.items():   # one node per desk
        builder.add_node(desk, lambda _, r=reply: {"reply": r})
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", router, path_map)
    return builder.compile()

graph = build(route, DESKS)

if __name__ == "__main__":
    for text in ("My stove in LL-10423 is broken. Refund please.",
                 "Do you sell trail maps?"):
        print(graph.invoke({"text": text})["reply"])
