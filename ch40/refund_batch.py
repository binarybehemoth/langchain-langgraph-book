"""Refund the day's approved requests and tell each customer.
Plain Python, as the shop ran it before it used LangGraph."""
from larch import shop


def pay(req: dict) -> str:
    paid = shop.refund_order(req["order_id"], req["amount"],
                             req["reason"])
    return paid["refund_id"]

def tell(req: dict, refund_id: str) -> str:
    email = shop.get_order(req["order_id"])["email"]
    mail = shop.send_email(email, "Your refund",
                           f"We refunded USD {req['amount']:.2f}"
                           f" ({refund_id}).")
    return mail["message_id"]

def run(requests: list[dict]) -> list[str]:
    done = []
    for req in requests:
        refund_id = pay(req)
        tell(req, refund_id)
        done.append(refund_id)
    return done
