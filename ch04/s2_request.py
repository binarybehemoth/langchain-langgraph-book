"""One chat request on the wire, sent with httpx."""
import json
import textwrap

import httpx

import larch
from larch import wire

larch.reset()
KEY = {"Authorization": "Bearer larch"}      # any key works here
body = {
    "model": "larch-sim-1",
    "max_completion_tokens": 200,
    "messages": [
        {"role": "system", "content": "Be brief and polite."},
        {"role": "user",
         "content": "Where is my order LL-12006?"},
    ],
}
with wire.serve(port=21040) as srv:          # the local endpoint
    url = srv.base_url + "/chat/completions"
    r = httpx.post(url, json=body, headers=KEY)
    no_key = httpx.post(url, json=body)

data = r.json()
print(r.status_code, " ".join(data))
choice = data["choices"][0]
print(textwrap.fill(json.dumps(choice["message"]), 66))
print("finish_reason:", choice["finish_reason"])
print("usage:", *(f"{k}={v}" for k, v in data["usage"].items()))
print(no_key.status_code, no_key.json()["error"]["code"])
