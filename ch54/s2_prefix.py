"""How much of each request repeats the one before it?"""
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

import json

import larch
from langchain_openai import ChatOpenAI
from larch import tokens, wire

from ch21.support_agent import PROMPT, build_agent
from ch24.tools import TopTools
from ch52.shop_agent import TASKS

ASKED = [t.messages[0] for t in list(TASKS.values())[:12]]


def bodies(prompt, middleware):
    """Twelve customers' requests, as the provider gets them."""
    start = len(srv.requests)
    for n, question in enumerate(ASKED):
        larch.reset()
        build_agent(llm, system_prompt=prompt(n),
                    middleware=middleware).invoke(
            {"messages": [("user", question)]})
    return srv.requests[start:]


READ, WRITE = 0.1, 1.25         # times the normal input price


def parts(body, tools_first):
    """The request in the order in which it is compared."""
    system, *talk = [json.dumps(m) for m in body["messages"]]
    tools = [json.dumps(t) for t in body.get("tools", [])]
    head = [*tools, system] if tools_first else [system, *tools]
    return head + talk


def measure(label, prompt=lambda n: PROMPT, middleware=()):
    got, line = bodies(prompt, middleware), f"{label:15}"
    for tools_first in (True, False):
        sent = [parts(body, tools_first) for body in got]
        size = sum(tokens.count(p) for r in sent for p in r)
        same = 0
        for before, now in zip(sent, sent[1:]):
            for a, b in zip(before, now):
                if a != b:
                    break               # the shared prefix ends
                same += tokens.count(b)
        bill = WRITE * (size - same) + READ * same
        line += f"{same / size:5.0%}{bill / len(sent):7,.0f}  "
    print(f"{line}{size / len(sent):,.0f}")


with wire.serve(port=21540) as srv:     # the local endpoint
    llm = ChatOpenAI(model="larch-sim-1", api_key="made-up",
                     base_url=srv.base_url, seed=0, timeout=30)
    print(f"{'':15}tools first   system first\n{'':15}"
          f" same billed   same billed  tokens")
    measure("all 12 tools")
    measure("clock in front",
            lambda n: f"It is 09:{n:02}. " + PROMPT)
    measure("tool selector", middleware=[TopTools(k=8)])
