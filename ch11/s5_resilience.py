"""Retry only the step that failed; bind; a fallback chain."""
import larch
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from larch import shop
from larch.models import scripted

larch.reset()
seen = []


def lookup(d: dict) -> str:       # a service call that costs
    seen.append(d["order_id"])
    order = shop.get_order(d["order_id"])
    return f"Summarize: {order['order_id']} is {order['status']}."


retry = dict(retry_if_exception_type=(ModelRateLimitError,),
             stop_after_attempt=2, wait_exponential_jitter=False)
model = scripted("Parcel stuck 8 days.\nCarrier: Pinecrest.",
                 fail_on=[1, 3, 5, 6], loop=True)   # these fail
first_line = model.bind(stop=["\n"])          # a fixed argument
look, text = RunnableLambda(lookup), StrOutputParser()
canned = RunnableLambda(lambda d: f"{d['order_id']}: to staff")
whole = (look | first_line | text).with_retry(**retry)
small = (look | first_line.with_retry(**retry) | text
         ).with_fallbacks([canned])
for chain in (whole, small, small):
    seen.clear()
    print(repr(chain.invoke({"order_id": "LL-12006"})),
          "| lookups:", len(seen), "| model calls:", model.calls)
