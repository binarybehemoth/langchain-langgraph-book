from textwrap import fill

import larch
from larch import shop
from larch.models import get_model
from larch.shop import ServiceError, gold

from ch21.support_agent import build_agent
from ch28.guardrails import Rules, identity, recipient

try:                            # S5: the service refuses anyone
    shop.create_return("LL-11502", "SLB-2501", "Not warm enough")
except ServiceError as e:
    print(fill(f"service: {e}", 66))
TASKS = {t.id: t for t in gold.agent_tasks}
for tid in ("t52", "t59"):      # 28.1's caller; a postscript
    for middleware in ([], [Rules(None, identity, recipient)]):
        larch.reset()
        agent = build_agent(get_model(seed=0),
                            middleware=middleware)
        ask = {"messages": [("user", TASKS[tid].messages[0])]}
        out = agent.invoke(ask)
        refused = [m.text.split(":")[0] for m in out["messages"]
                   if m.type == "tool" and m.status == "error"]
        s = shop.default()
        print(f"{tid} rules={len(middleware)} refunds:",
              len(s.ledger("LL-10423")), "mails:",
              len(s.outbox()), "refused:", refused)
