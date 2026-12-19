"""A response cache: the second identical call costs nothing."""
import larch
from langchain_core.caches import InMemoryCache
from larch import clock
from larch.models import echo

larch.reset()
model = echo(cache=InMemoryCache())
ask = "What is your return policy?"
first = model.invoke(ask)
second = model.invoke(ask)
print("calls:", model.calls, "| same id:", first.id == second.id,
      f"| model time: {clock.elapsed():.1f} s")
usage = second.usage_metadata
print("the hit reports", usage["total_tokens"], "tokens and",
      "total_cost", usage["total_cost"])
list(model.stream(ask))
print("calls after a stream of the same question:", model.calls)
