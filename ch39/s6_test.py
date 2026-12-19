"""Testing a subgraph alone, and its parent without it."""
from langchain.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import larch
from larch.models import call, scripted
from ch34.agent_graph import AgentGraphState, build
from ch39.s2_wrapped import Claim, claim_flow, from_agent
from ch39.s2_wrapped import to_agent

CLAIM = {"order_id": "LL-10423", "problem": "The stove broke.",
         "email": "maya.ortiz@fernmail.example"}

def test_contract():                     # the border, in writing
    sent = set(to_agent(CLAIM))          # keys that go in
    back = set(from_agent({"messages": [AIMessage("Hi.")]}))
    assert sent <= set(AgentGraphState.__annotations__)
    assert back <= set(Claim.__annotations__)

def test_child():                        # the agent, scripted
    model = scripted(call("get_order", order_id="LL-10423"),
                     "The stove cost USD 54.00.")
    out = from_agent(build(model).invoke(to_agent(CLAIM)))
    assert out == {"answer": "The stove cost USD 54.00.",
                   "tools": ["get_order"]}

def test_parent():                       # the workflow, a stub
    ok = {"messages": [AIMessage("Ok.")]}   # the stub's answer
    out = claim_flow(RunnableLambda(lambda _: ok)).invoke(CLAIM)
    assert (out["answer"], out["refunded"]) == ("Ok.", 0.0)

for test in (test_contract, test_child, test_parent):
    larch.reset()
    test()
    print("passed:", test.__name__)
