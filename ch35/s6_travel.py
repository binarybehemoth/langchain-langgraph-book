"""Replay and fork on the agent's thread, with the shop's ledger."""
import larch
from langgraph.checkpoint.memory import InMemorySaver
from larch import shop
from larch.models import call, scripted

from ch34.agent_graph import build


def ledger():                           # refunds of LL-10423
    rows = shop.default().ledger("LL-10423")
    return [r["amount"] for r in rows]


larch.reset()
model = scripted(
    call("refund_order", order_id="LL-10423", amount=45.0,
         reason="defective igniter"),   # the wrong amount
    "I have refunded USD 45.00.",       # first run
    "I have refunded USD 45.00.",       # replay
    "I have refunded USD 54.00.")       # fork
agent = build(model, checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "maya-6"}}
agent.invoke({"messages": [("user", "My Spark 2 stove from "
              "LL-10423 is defective. Please refund it.")]}, cfg)
before = next(s for s in agent.get_state_history(cfg)
              if s.next == ("tools",))  # the refund is due

for part in agent.stream(None, before.config, version="v2",
                         stream_mode="updates"):   # replay
    print("replayed:", list(part["data"]))
print("ledger:", ledger(), "| model calls:", model.calls)

wrong = before.values["messages"][-1]   # holds the tool call
tc = wrong.tool_calls[0]
fixed = wrong.model_copy(update={"tool_calls": [
    {**tc, "args": {**tc["args"], "amount": 54.0}}]})  # same id
fork = agent.update_state(before.config, {"messages": [fixed]})
out = agent.invoke(None, fork)
print(out["messages"][-1].text, "| ledger:", ledger())
