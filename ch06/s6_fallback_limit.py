"""A fallback model, and a rate limiter on the client side."""
import time

from langchain.rate_limiters import InMemoryRateLimiter
from langchain_core.exceptions import ModelError
from larch.models import echo, scripted

primary = scripted("Never said.", fail_on=[1])      # call 1 fails
backup = echo(model_name="larch-sim-1-mini")
model = primary.with_fallbacks([backup],
                               exceptions_to_handle=(ModelError,))
reply = model.invoke("Where is my order LL-12006?")
print("answered by", reply.response_metadata["model_name"])

limited = echo(rate_limiter=InMemoryRateLimiter(
    requests_per_second=5, check_every_n_seconds=0.05))
start = time.perf_counter()
limited.batch(["Where is LL-12006?"] * 4)
print(f"4 calls: {time.perf_counter() - start:.1f} s")
