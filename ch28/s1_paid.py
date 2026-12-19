import larch
from larch import shop
from larch.models import get_model
from larch.show import show

from ch21.support_agent import build_agent

WRONG = ("Refund the stove on order LL-10423 please, it's "
         "broken. My email is jonah.whitley@quartzpost.example")
larch.reset()
agent = build_agent(get_model(seed=0))      # errs at its rates
out = agent.invoke({"messages": [("user", WRONG)]})
print("calls:", [c["name"] for m in out["messages"][1:]
                 if m.type == "ai" for c in m.tool_calls])
refunds = shop.default().ledger("LL-10423")     # the money
print("refunds on LL-10423:", len(refunds))
show(out["messages"][-1])
