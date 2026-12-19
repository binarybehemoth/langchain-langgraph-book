"""What crosses a handoff: three choices, one money desk."""
from langchain.messages import HumanMessage

import larch
from larch import shop, tokens
from larch.cost import Budget
from larch.models import get_model
from larch.sim import summarizer_model

from ch44.front_desk import desk

SAID = ("The igniter of the Spark 2 stove from LL-10423 stopped "
        "clicking. Refund the stove only, I am keeping the pad. "
        "maya.ortiz@fernmail.example")

larch.reset()                          # the orders desk's turn
model = get_model()
seen = desk("orders", None, model).invoke(
    {"messages": [("user", SAID)]})["messages"][:3]
note = summarizer_model().invoke(      # one more model call
    [("user", "Summarize:\n" + "\n".join(
        f"{m.type}: {m.text}" for m in seen))]).text
CARRY = {"whole history": seen,
         "a summary": [HumanMessage(note)],
         "a task": [HumanMessage("Refund order LL-10423 for "
                                 "maya.ortiz@fernmail.example.")]}

for name, sent in CARRY.items():
    larch.reset()                      # a fresh shop, same model
    spent = Budget()
    out = desk("money", None, model).invoke(
        {"messages": sent}, {"callbacks": [spent]})
    paid = [r["amount"]
            for r in shop.default().ledger("LL-10423")]
    print(f"{name:13} {tokens.count_messages(sent):4} carried, "
          f"{spent.calls} calls, {spent.input_tokens:5,} in, "
          f"refunds {paid}")
    print("   ", out["messages"][-1].text[:60])
