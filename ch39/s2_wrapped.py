"""The agent of 34.4 as one step of a claim workflow."""
from langchain.messages import HumanMessage
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

import larch
from larch import shop
from ch34.agent_graph import build


class Claim(TypedDict, total=False):     # the workflow's state
    order_id: str
    email: str
    problem: str
    answer: str                          # what the agent said
    tools: list[str]                     # which tools it called
    refunded: float                      # what the ledger says

def audit(state: Claim) -> dict:         # a fixed step, in code
    order = shop.get_order(state["order_id"])
    return {"refunded": order["refunded"]}


def to_agent(claim: Claim) -> dict:      # parent -> child
    text = (f"{claim['problem']} Order {claim['order_id']}, "
            f"email {claim['email']}.")
    return {"messages": [HumanMessage(text)]}

def from_agent(out: dict) -> dict:       # child -> parent
    msgs = out["messages"]
    tools = [c["name"] for m in msgs for c in getattr(
        m, "tool_calls", [])]
    return {"answer": msgs[-1].text, "tools": tools}

def claim_flow(agent):
    def agent_step(state: Claim) -> dict:
        return from_agent(agent.invoke(to_agent(state)))
    return (StateGraph(Claim).add_sequence([agent_step, audit])
            .add_edge(START, "agent_step").compile(name="claims"))

if __name__ == "__main__":
    larch.reset()
    flow = claim_flow(build())           # get_model(): simulated
    out = flow.invoke({"order_id": "LL-10423", "problem":
                       "The stove arrived broken, refund please.",
                       "email": "maya.ortiz@fernmail.example"})
    print("keys:", ", ".join(sorted(out)))
    print("tools:", out["tools"], "| refunded:", out["refunded"])
    print("answer:", out["answer"].split(". ")[0] + ". ...")
    drawn = flow.get_graph(xray=True).nodes
    print("x-ray:", ", ".join(n for n in drawn if "__" not in n))
