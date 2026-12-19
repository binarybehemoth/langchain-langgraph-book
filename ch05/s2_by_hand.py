"""The shop assistant by hand: raw HTTP, a loop, a dispatcher."""
import json
import textwrap
import time

import httpx

import larch
from larch import shop, wire
from larch.shop import ServiceError

from ch05.s1_task import QUESTION, SYSTEM, passes

def schema(name: str, description: str) -> dict:
    """A Chat Completions tool that takes one order id."""
    order_id = {"type": "string",
                "description": "Order id such as LL-12006"}
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {"order_id": order_id},
                       "required": ["order_id"],
                       "additionalProperties": False}}}

TOOLS = {  # name -> (Python function, schema sent to the model)
    "get_order": (shop.get_order, schema(
        "get_order", "Look up an order: items, status, totals.")),
    "track_shipment": (shop.track_shipment, schema(
        "track_shipment", "Track an order's parcel: carrier, "
        "status, scans, ETA, days since the last scan.")),
}
MAX_STEPS = 8          # a model that never stops must not run on
RETRY = {429, 500, 502, 503}   # busy or failing: worth a retry

def post(http: httpx.Client, body: dict) -> dict:
    """POST the request; on RETRY codes wait and try 3 times."""
    for attempt in range(1, 4):
        response = http.post("/chat/completions", json=body)
        if response.status_code not in RETRY or attempt == 3:
            response.raise_for_status()   # other 4xx: give up
            return response.json()
        wait = response.headers.get("retry-after", attempt)
        time.sleep(float(wait))

def run_agent(question: str, http: httpx.Client) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    body = {"model": "larch-sim-1", "messages": messages,
            "tools": [spec for _, spec in TOOLS.values()]}
    tokens = 0             # body holds the list itself, so every
                           # append goes out with the next POST
    for step in range(1, MAX_STEPS + 1):
        data = post(http, body)
        tokens += data["usage"]["total_tokens"]
        choice = data["choices"][0]
        reply = choice["message"]
        messages.append(reply)                # keep the history
        calls = reply.get("tool_calls") or []
        print(f"step {step}: {choice['finish_reason']}",
              [c["function"]["name"] for c in calls])
        if choice["finish_reason"] == "length":   # cut off
            raise RuntimeError("reply cut off at the token limit")
        if not calls:                         # a final answer
            print(f"requests: {step}, tokens: {tokens}")
            return reply["content"]
        for call in calls:                    # in the given order
            messages.append(dispatch(call))
    raise RuntimeError(f"no answer after {MAX_STEPS} steps")

def dispatch(call: dict) -> dict:
    """Run one tool call; every failure becomes text for the
    model, never an exception that ends the conversation."""
    name = call["function"]["name"]
    if name not in TOOLS:
        content = f"Error: there is no tool named {name!r}."
    else:
        function, _ = TOOLS[name]
        try:
            args = json.loads(call["function"]["arguments"])
            content = json.dumps(function(**args))
        except json.JSONDecodeError as e:
            content = f"Error: arguments are not JSON ({e.msg})."
        except TypeError as e:            # missing or extra keys
            content = f"Error: bad arguments: {e}."
        except ServiceError as e:         # the shop said no
            content = f"Error: {e}"
    return {"role": "tool", "tool_call_id": call["id"],
            "content": content}

if __name__ == "__main__":
    larch.reset()
    with (wire.serve(port=21050) as server,
          httpx.Client(base_url=server.base_url, timeout=30.0,
                       headers={"Authorization": "Bearer larch"})
          as http):
        answer = run_agent(QUESTION, http)
    print(textwrap.fill(answer, 66))
    print("passes the check:", passes(answer))
