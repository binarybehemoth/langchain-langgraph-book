"""The refund workflow of 36.3 as plain functions: three tasks and
an entrypoint. Importable; the saver lives as long as the module."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.types import interrupt

from larch import shop

from ch36.refund_flow import AUTO_LIMIT, Approval, refund_key


@task
def lookup(req: dict) -> dict | None:
    order = shop.get_order(req["order_id"])
    lines = {i["sku"]: i["line_total"] for i in order["items"]}
    amount = lines.get(req["sku"])
    if amount is None or amount > order["refundable"]:
        return None                          # not refundable
    return {"amount": amount, "email": order["email"]}

@task
def notify(req: dict, found: dict, refund_id: str) -> str:
    mail = shop.send_email(
        found["email"], f"Refund for {req['order_id']}",
        f"We refunded USD {found['amount']:.2f}"
        f" (reference {refund_id}).")
    return mail["message_id"]

@task
def refund(req: dict, amount: float, reviewer: str | None) -> str:
    paid = shop.refund_order(
        req["order_id"], amount, req["reason"],
        approved_by=reviewer, idempotency_key=refund_key(req))
    return paid["refund_id"]

@entrypoint(checkpointer=InMemorySaver())
def refund_func(req: dict) -> dict:
    found = lookup(req).result()             # a future, its value
    if found is None:
        return {"decision": "not_refundable"}
    reviewer = None
    if found["amount"] > AUTO_LIMIT:         # ask a person (37.2)
        answer = interrupt({**req, "amount": found["amount"]},
                           response_schema=Approval)
        if not answer.approved:
            return {"decision": "rejected"}
        reviewer = answer.reviewer
    refund_id = refund(req, found["amount"], reviewer).result()
    message_id = notify(req, found, refund_id).result()
    return {"refund_id": refund_id, "message_id": message_id}
