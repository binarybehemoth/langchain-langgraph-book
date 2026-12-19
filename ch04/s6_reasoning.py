"""A reasoning reply on the wire: thinking you pay for."""
import httpx

import larch
from larch import wire
from larch.models import scripted, think

larch.reset()
KEY = {"Authorization": "Bearer larch"}
model = scripted(think(
    "No scan for 8 days and the ETA has passed, so the parcel "
    "counts as stuck and a carrier trace is due.",
    then="Your parcel is late; a carrier trace is next."))
with wire.serve(model, port=21046) as srv:
    url = srv.base_url + "/chat/completions"
    r = httpx.post(url, headers=KEY, json={
        "model": "larch-sim-1", "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "LL-12006?"}]})
data = r.json()
message, usage = data["choices"][0]["message"], data["usage"]
print("content:  ", message["content"])
print("reasoning:", message["reasoning_content"][:46], "...")
print("completion_tokens:", usage["completion_tokens"])
print("  of which reasoning_tokens:",
      usage["completion_tokens_details"]["reasoning_tokens"])
