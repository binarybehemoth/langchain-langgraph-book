"""invoke with role tuples; stream and add the chunks."""
import larch
from larch.models import echo

larch.reset()
model = echo()                  # says back what it was asked
ask = "Where is my order LL-12006?"
reply = model.invoke([("system", "Be brief."), ("user", ask)])
print([type(m).__name__ for m in model.last_turn.messages])
print(type(reply).__name__, "|", reply.text)
meta = reply.response_metadata
print(reply.usage_metadata, meta["finish_reason"])

chunks = list(model.stream(ask))
print(" | ".join(c.text for c in chunks))
total = chunks[0]
for c in chunks[1:]:
    total = total + c
print(type(total).__name__, "|", total.text)
last = chunks[-1]
print(repr(last.text), last.chunk_position,
      "| tokens on it:", last.usage_metadata["total_tokens"],
      "| on the one before:", chunks[-2].usage_metadata)
