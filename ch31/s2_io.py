"""Input, output and private state."""
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph


class Question(TypedDict):       # what a caller may send
    question: str

class Answer(TypedDict):         # what a caller gets back
    answer: str

class Overall(Question, Answer): # every public key
    order_id: str

class Private(TypedDict):        # a key between two nodes only
    tracking: str

def find(state: Question) -> dict:
    print("find  sees", sorted(state))
    return {"order_id": "LL-12006", "tracking": "PP5895484918"}

def reply(state: Private) -> dict:
    print("reply sees", sorted(state))
    return {"answer": f"Tracking number {state['tracking']}."}


graph = (StateGraph(Overall, input_schema=Question,
                    output_schema=Answer)
         .add_sequence([find, reply]).add_edge(START, "find")
         .compile())
print(graph.invoke({"question": "Where is LL-12006?",
                    "order_id": "LL-99999"}))     # dropped
