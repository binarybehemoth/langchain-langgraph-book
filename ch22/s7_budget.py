"""The token budget and the audit log on one refund (S2)."""
import larch
from larch import shop
from larch.models import call, scripted
from larch.show import table

from ch21.support_agent import build_agent
from ch22.middleware import AuditLog, TokenBudget

larch.reset()
model = scripted(call("get_order", order_id="LL-10423"),
                 call("refund_order", order_id="LL-10423",
                      amount=54.0, reason="defective"),
                 "I have refunded USD 54.00 to your card.")
audit = AuditLog()
agent = build_agent(model, middleware=[audit, TokenBudget(5_000)])
out = agent.invoke({"messages": [("user", "LL-10423 is broken")]})
print("refunds:", len(shop.default().ledger(order_id="LL-10423")),
      "| tokens used:", out["tokens_used"])
print(out["messages"][-1].text)
table(audit.events, headers=["kind", "tokens", "calls", "tool",
                             "status", "seconds"])
