"""A refund desk inside a help desk: shared keys."""
import operator
from typing import Annotated

from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

import larch
from larch import shop


class Desk(TypedDict, total=False):      # the refund desk's state
    order_id: str
    amount: float                        # private: Help lacks it
    decision: str
    log: Annotated[list[str], operator.add]

def price(state: Desk) -> dict:
    item = shop.get_order(state["order_id"])["items"][0]
    return {"amount": item["unit_price"], "log": ["priced"]}

def decide(state: Desk) -> dict:
    ok = state["amount"] <= 100          # the assistant's limit
    return {"decision": "refund" if ok else "ask",
            "log": ["decided"]}

class Help(TypedDict, total=False):      # the help desk's state
    order_id: str
    decision: str
    log: Annotated[list[str], operator.add]

def close(state: Help) -> dict:
    return {"log": [f"closed: {state['decision']}"]}


refund_desk = (StateGraph(Desk).add_sequence([price, decide])
               .add_edge(START, "price")
               .compile(name="refund_desk"))   # the node's name

help_desk = (StateGraph(Help)
             .add_node("intake", lambda s: {"log": ["intake"]})
             .add_node(refund_desk)       # a graph as a node
             .add_node(close)
             .add_edge(START, "intake")
             .add_edge("intake", "refund_desk")
             .add_edge("refund_desk", "close")
             .compile(name="help_desk"))

if __name__ == "__main__":
    larch.reset()
    out = help_desk.invoke({"order_id": "LL-10877"})
    print("keys: ", sorted(out))
    print("log:  ", out["log"])
    alone = refund_desk.invoke({"order_id": "LL-10877",
                                "log": ["intake"]})
    print("alone:", alone["log"])        # the desk on its own
    drawn = help_desk.get_graph(xray=True).nodes
    print("x-ray:", ", ".join(n for n in drawn if "__" not in n))
