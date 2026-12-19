"""S6 through the functional refund: the mail server fails, the run
resumes, and the saver shows what it kept."""
import larch
from larch import shop

from ch36.refund_flow import S6
from ch40.refund_func import refund_func

larch.reset()
CFG = {"configurable": {"thread_id": "LL-10423"}}
saver = refund_func.checkpointer
try:
    for update in refund_func.stream(S6, CFG):   # one per task
        if "refund" in update:              # the mail server goes
            shop.default().fail_next()      # down for one call
except shop.ServiceError as e:
    print("stopped:", e)
saved = saver.get_tuple(CFG)
kept = sorted(repr(v) for _, c, v in saved.pending_writes
              if c == "__return__")
print(f"checkpoint {saved.metadata['step']} holds",
      list(saved.checkpoint["channel_values"]), "and results:")
print(*kept, sep="\n")
print(refund_func.invoke(None, CFG))
steps = [c.metadata["step"] for c in saver.list(CFG)]
print("checkpoints", steps, "| ledger rows",
      len(shop.default().ledger("LL-10423")),
      "| emails", len(shop.default().outbox()))
