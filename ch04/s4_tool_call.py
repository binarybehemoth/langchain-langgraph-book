"""A tool call on the wire: declare it, receive it, answer it."""
import json
import textwrap

import httpx

import larch
from larch import shop, wire

larch.reset()
TRACK = {"type": "function", "function": {
    "name": "track_shipment",
    "description": "Where the parcel of an order is now.",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {
            "type": "string", "description": "Like LL-12006"}},
        "required": ["order_id"]}}}
KEY = {"Authorization": "Bearer larch"}
messages = [{"role": "user",
             "content": "Where is my order LL-12006?"}]
with wire.serve(port=21042) as srv:
    def ask():
        body = {"model": "larch-sim-1", "tools": [TRACK],
                "messages": messages}
        r = httpx.post(srv.base_url + "/chat/completions",
                       json=body, headers=KEY)
        return r.json()["choices"][0]

    first = ask()
    msg = first["message"]
    print("finish_reason:", first["finish_reason"])
    print(textwrap.fill(json.dumps(msg), 66))

    call = msg["tool_calls"][0]
    args = json.loads(call["function"]["arguments"])  # -> dict
    result = shop.track_shipment(**args)  # your code runs it
    messages.append(msg)               # the call, as received
    messages.append({"role": "tool", "tool_call_id": call["id"],
                     "content": json.dumps(result)})
    second = ask()
    print("finish_reason:", second["finish_reason"])
    print(textwrap.fill(second["message"]["content"], 66))
