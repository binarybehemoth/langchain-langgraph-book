"""A review card built from the shop's records; an edit (27.4)."""
import larch
from langgraph.types import Command
from larch import shop

from review import ASK, GATE, TENT, Ctx, build


def card(tool_call, state, runtime) -> str:
    """What the supervisor needs, from the shop, not the model."""
    args = tool_call["args"]
    order = shop.default().get_order(args["order_id"])
    item = next((i["name"] for i in order["items"]
                 if i["line_total"] == args["amount"]), "part")
    rule = "a manager" if args["amount"] > 500 else "a supervisor"
    return (f"Refund USD {args['amount']:.2f} of USD "
            f"{order['paid']:.2f} paid on {order['order_id']}\n"
            f"Item: {item}, delivered "
            f"{order['days_since_delivery']} days ago\n"
            f"Customer: {order['customer_name']}, "
            f"{order['email']}\n"
            f"Rule: above USD 100.00 needs {rule} (hb-042)")


larch.reset()
gate = {"refund_order": {**GATE["refund_order"],
                         "description": card}}
agent = build(TENT, "I refunded USD 100.00.", gate=gate)
config = {"configurable": {"thread_id": "jonah-4"}}
out = agent.invoke(ASK, config, version="v2", context=Ctx())
asked = out.interrupts[0].value["action_requests"][0]
print(asked["description"])
less = {"name": "refund_order",
        "args": {**TENT["args"], "amount": 100}}
edit = {"type": "edit", "edited_action": less}
out = agent.invoke(Command(resume={"decisions": [edit]}), config,
                   version="v2", context=Ctx("ST-03"))
ai, told = out.value["messages"][1:3]
paid = shop.default().ledger(order_id="LL-10877")[0]
print("model asked", ai.tool_calls[0]["args"]["amount"], "| paid",
      paid["amount"], "by", paid["approved_by"])
print("model reads:", told.text[:48], "...")
