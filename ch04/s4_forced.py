"""Forced, cut-off and parallel tool calls on the wire."""

import httpx

import larch
from larch import wire
from larch.models import call, scripted

larch.reset()
TRACK = {"type": "function", "function": {     # as in s4_tool_call
    "name": "track_shipment",
    "description": "Where the parcel of an order is now.",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {
            "type": "string", "description": "Like LL-12006"}},
        "required": ["order_id"]}}}
KEY = {"Authorization": "Bearer larch"}


def post(srv, text, **extra):
    body = {"model": "larch-sim-1", "tools": [TRACK], **extra,
            "messages": [{"role": "user", "content": text}]}
    r = httpx.post(srv.base_url + "/chat/completions", json=body,
                   headers=KEY)
    return r.json()["choices"][0]


def calls(choice):
    return [(c["id"], c["function"]["arguments"])
            for c in choice["message"].get("tool_calls") or []]


with wire.serve(port=21043) as srv:          # simulated assistant
    out = post(srv, "Hello!", tool_choice="required")
    print("required:", calls(out))
    out = post(srv, "Where is my order LL-12006?",
               max_completion_tokens=13)
    print("cut off: ", out["finish_reason"], calls(out)[0][1])

two = [call("track_shipment", order_id="LL-10423"),
       call("track_shipment", order_id="LL-11873")]
with wire.serve(scripted(two, two), port=21044) as srv:
    for extra in ({}, {"parallel_tool_calls": False}):
        out = post(srv, "Where are both of my parcels?", **extra)
        print("parallel_tool_calls:", extra.get(
            "parallel_tool_calls", "default"))
        for call_id, args in calls(out):
            print("   ", call_id, args)
