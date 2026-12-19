"""A running total of refunds per customer and day: previous and
entrypoint.final."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint

CAP = 100.00                     # what one agent may refund alone


@entrypoint(checkpointer=InMemorySaver())
def watch(amount: float, *, previous: float | None = None
          ) -> entrypoint.final[str, float]:
    total = (previous or 0.0) + amount
    verdict = "ok" if total <= CAP else f"review: USD {total:.2f}"
    return entrypoint.final(value=verdict, save=total)

maya = {"configurable": {"thread_id": "customer-1:2026-12-01"}}
jonah = {"configurable": {"thread_id": "customer-2:2026-12-01"}}
for cfg, amount in (maya, 54.0), (jonah, 45.0), (maya, 54.0):
    print(f"{amount:.2f} -> {watch.invoke(amount, cfg)}")
saved = watch.checkpointer.get_tuple(maya).checkpoint
print("get_state:", watch.get_state(maya).values, "| saved:",
      saved["channel_values"]["__previous__"])
