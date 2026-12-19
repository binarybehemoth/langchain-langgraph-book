"""A crash between the refund and the reply: plain loop and graph."""
import larch
from langgraph.checkpoint.memory import InMemorySaver
from larch import shop
from larch.models import call, scripted
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent


def paid() -> str:
    """The refunds of LL-10423 in the default shop's ledger."""
    rows = shop.default().ledger("LL-10423")
    total = sum(row["amount"] for row in rows)
    return f"{len(rows)} refund(s), USD {total:.2f}"


ASK = ("user", "The stove of LL-10423 won't light. Refund it.")
REFUND = call("refund_order", order_id="LL-10423", amount=54.0,
              reason="igniter does not click")
TOOLS = {t.name: t for t in make_tools(names=["refund_order"])}
model = scripted(              # call 2 dies before the reply
    lambda turn: "Refunded USD 54.00." if turn.tool_results
    else REFUND, loop=True, fail_on=[2],
    fail_with=RuntimeError("the process died here"))

def plain() -> str:            # the loop of 21.1
    messages, llm = [ASK], model.bind_tools(list(TOOLS.values()))
    while True:
        reply = llm.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.text
        for c in reply.tool_calls:
            messages.append(TOOLS[c["name"]].invoke(c))

larch.reset()
for run in (1, 2):             # the operator starts it again
    try:
        print(f"plain run {run} | {plain()}")
    except RuntimeError as e:
        print(f"plain run {run} | {e}")
print("plain        |", paid())

larch.reset()                  # a fresh shop, model call 1
agent = build_agent(model, tools=list(TOOLS.values()),
                    checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "maya-30"}}
try:
    agent.invoke({"messages": [ASK]}, cfg)
except RuntimeError as e:
    print(f"graph run 1 | {e} | next:", agent.get_state(cfg).next)
out = agent.invoke(None, cfg)  # no new input: continue
print("graph resume |", out["messages"][-1].text)
print("graph        |", paid())
