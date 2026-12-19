"""A model that signs for the supervisor, and the cure (27.1)."""
import larch
from larch import shop
from larch.models import call, scripted

from ch21.support_agent import build_agent
from review import ASK, Ctx, Signature

SIGNED = call("refund_order", order_id="LL-10877", amount=349.0,
              reason="pole hub", approved_by="Tomasz Wilk")
for middleware in ([], [Signature()]):
    larch.reset()
    agent = build_agent(scripted(SIGNED, "Done."),
                        middleware=middleware, context_schema=Ctx)
    out = agent.invoke(ASK, context=Ctx())     # nobody was asked
    paid = shop.default().ledger(order_id="LL-10877")
    print(f"{len(middleware)} middleware:",
          [(r["amount"], r["approved_by"]) for r in paid] or
          out["messages"][2].text[:44] + " ...")
