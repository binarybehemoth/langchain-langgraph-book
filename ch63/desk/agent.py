"""The support desk: the agent of 21.2 with its policies."""
from langchain.agents.middleware import HumanInTheLoopMiddleware

from ch21.support_agent import build_agent
from ch22.middleware import AuditLog
from ch54.guard import CostGuard
from ch59.designs import FactsOnly, OwnAddress
from ch63.desk.memory import Memory
from ch63.desk.policy import Owner, Signature, needs_person
from larch import shop as shops

REVIEWS = {"get_product", "search_products"}
ASK_FIRST = {"refund_order": {
    "allowed_decisions": ["approve", "edit", "reject"],
    "when": needs_person}}


def build(shop=None, *, model=None, store=None,
          checkpointer=None, sink=None, remember=None):
    """The desk. It remembers customers if it has a store; on
    the Agent Server, which brings store and saver, pass
    remember=True instead."""
    if remember is None:
        remember = store is not None
    middleware = [
        Owner(shop or shops.default()),  # whose conversation
        *([Memory()] if remember else []),
        FactsOnly(REVIEWS),          # strangers' prose stays out
        OwnAddress(),                # mail only to the customer
        CostGuard(0.02),             # USD per answer (54.8)
        HumanInTheLoopMiddleware(interrupt_on=ASK_FIRST),
        Signature(),                 # the model cannot sign
        AuditLog(sink=sink),         # innermost: what really ran
    ]
    return build_agent(model, shop=shop, middleware=middleware,
                       store=store, checkpointer=checkpointer,
                       context_schema=dict, name="desk")
