"""Mistakes 10, 18 and 19 of 53.6: a listener or a server needed.

10: tracing is switched on toward a listener on this machine
    (port 21532), in a child process per setting; no key is set.
18, 19: the local Agent Server through ch56.server_ctl.server
    (port 21531, tracing off), stopped at the end of each block.
About 30 s. Nothing leaves 127.0.0.1.
"""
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
import socket
import subprocess
import sys
import time

if len(sys.argv) > 1:               # the child: one traced run
    _connect = socket.socket.connect

    def local_only(self, address):  # refuse any other machine
        if isinstance(address, tuple) and address[0] not in (
                "127.0.0.1", "::1", "localhost"):
            raise ConnectionRefusedError(f"not local: {address}")
        return _connect(self, address)
    socket.socket.connect = local_only
    os.environ.update(json.loads(sys.argv[1]))
    from langchain_core.tracers.langchain import (
        wait_for_all_tracers)
    from larch.models import call, scripted

    from ch21.support_agent import build_agent
    build_agent(scripted(call("get_order", order_id="LL-12006"),
                         "It is late.")).invoke(
        {"messages": [("user", "Where is LL-12006?")]})
    wait_for_all_tracers()
    sys.exit()

from langgraph_sdk import get_sync_client

from ch50.listener import Listener, listen
from ch56.server_ctl import server

ADDRESS = {"LANGSMITH_AGENT_ID": "shop-support",
           "LANGSMITH_AGENT_ENVIRONMENT": "staging"}
with listen(21532) as url:          # mistake 10
    for label, extra in (("address", ADDRESS), ("address and "
                         "project", ADDRESS | {
                             "LANGSMITH_PROJECT": "shop"})):
        Listener.got.clear()
        child = subprocess.run(
            [sys.executable, __file__, json.dumps(
                {"LANGSMITH_TRACING": "true",
                 "LANGSMITH_ENDPOINT": url,
                 "LANGCHAIN_ENDPOINT": url} | extra)],
            capture_output=True, text=True, timeout=120)
        warned = [line for line in child.stderr.splitlines()
                  if "not traced" in line][:1]
        print(f"10 {label}: {len(Listener.got)} posts received",
              *[w[-60:] for w in warned])

for jobs in (1, 2):                 # mistakes 18 and 19
    with server("ch53/server", port=21531, jobs=jobs) as url:
        client = get_sync_client(url=url, api_key=None)
        runs = []
        for _ in range(2):          # two slow jobs, 3 s each
            t = client.threads.create()["thread_id"]
            runs.append((t, client.runs.create(
                t, "slow", input={})["run_id"]))
        time.sleep(1.5)
        seen = [client.runs.get(t, r)["status"] for t, r in runs]
        print(f"18 jobs={jobs}: after 1.5 s the runs are {seen}")
        for t, r in runs:
            client.runs.join(t, r)
        if jobs == 2:
            t = client.threads.create()["thread_id"]
            r = client.runs.create(t, "asks", input={})["run_id"]
            client.runs.join(t, r)
            print("19 run:", client.runs.get(t, r)["status"],
                  "| thread:", client.threads.get(t)["status"])
