"""The desk on a local Agent Server, with the logins of 56.8."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import time
from pathlib import Path

import jwt
from langgraph_sdk import get_sync_client

from ch56.server.auth import KEY        # made up for the book
from ch56.server_ctl import server

PROJECT = Path(__file__).parent / "server"
YES = {"resume": {"decisions": [{"type": "approve"}]}}


def signed_in(url: str, who: str, role: str):
    """A client with a test login token, valid for an hour."""
    claims = {"sub": who, "role": role, "aud": "support",
              "exp": int(time.time()) + 3600}
    token = jwt.encode(claims, KEY, "HS256")
    return get_sync_client(url=url, api_key=None, headers={
        "Authorization": f"Bearer {token}"})


def asks(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


with server(PROJECT, port=21630) as url:
    maya = signed_in(url, "maya.ortiz@fernmail.example",
                     "customer")
    lena = signed_in(url, "ST-03", "supervisor")
    one = maya.threads.create()["thread_id"]
    maya.runs.wait(one, "desk", input=asks(
        "Please refund the dented stove of order LL-10423."
        " My email is maya.ortiz@fernmail.example"))
    print("after Maya:", maya.threads.get_state(one)["next"])
    out = lena.runs.wait(one, "desk", command=YES)
    print("after Lena:", out["messages"][-1]["content"][:52])
    paid = [m["content"] for m in out["messages"] if
            m["type"] == "tool" and m["name"] == "refund_order"]
    print("signed by:", re.findall(r'"approved_by": "[^"]+"',
                                   paid[0]))
    two = maya.threads.create()["thread_id"]
    out = maya.runs.wait(two, "desk",
                         input=asks("Where is my order?"))
    print("back, Maya:", out["messages"][-1]["content"][:54])
    for item in lena.store.search_items(("customers",))["items"]:
        print("store:", item["namespace"])
        print("      ", *[f"{k}={v}" for k, v in
                          item["value"].items()])
    owen = signed_in(url, "owen.pritchard@slatemail.example",
                     "customer")
    three = owen.threads.create()["thread_id"]
    out = owen.runs.wait(three, "desk", input=asks(
        "Where is order LL-10877? My email is"
        " jonah.whitley@quartzpost.example"))
    for m in out["messages"][1:]:
        said = m["content"] or m["tool_calls"][0]["name"]
        print(f"Owen's {m['type']:4}", said[:52])
