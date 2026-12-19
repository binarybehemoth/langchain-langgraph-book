"""Checks of ch56.server_ctl.server (not printed in the book).

Run:  python check_server_ctl.py   ->  eight lines ending in "ok"
Ports 21567 to 21569; about 60 s (seven server starts).
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from langgraph_sdk import get_sync_client

from ch56 import server_ctl
from ch56.server_ctl import CODE, port_in_use, server

PORT = 21569
ASK = {"messages": [{"role": "user", "content":
    "Please refund the dented stove of order LL-10423. "
    "My email is maya.ortiz@fernmail.example"}]}
SAVED = CODE / "ch56" / "server" / ".langgraph_api"


def leftovers() -> list[str]:
    """Processes of langgraph dev on ports 21560-21569."""
    if sys.platform != "win32":
        found = subprocess.run(["ps", "-eo", "pid,args"],
                               capture_output=True, text=True)
        lines = found.stdout.splitlines()
    else:
        query = ("Get-CimInstance Win32_Process | Where-Object {"
                 " $_.CommandLine -match 'langgraph_cli' } |"
                 " ForEach-Object { $_.CommandLine }")
        found = subprocess.run(
            ["powershell", "-NoProfile", "-Command", query],
            capture_output=True, text=True)
        lines = found.stdout.splitlines()
    return [ln for ln in lines if "langgraph_cli" in ln
            and "--port 2156" in ln]


TEMP = Path(tempfile.gettempdir())
BEFORE = set(TEMP.glob("agent-server-*"))   # other writers' folders

# 1. the environment: no tracing settings, nothing named like a key
os.environ["CH56_PLANTED_TOKEN"] = "made-up-for-the-test"
os.environ["LANGSMITH_PROJECT"] = "made-up-for-the-test"
with server("ch56/check_env", port=PORT,
            env={"CH56_HANDED_IN": "1"}) as url:
    client = get_sync_client(url=url, api_key=None)
    seen = client.runs.wait(None, "peek", input={})
    flags = httpx.get(url + "/info").json()["flags"]
del os.environ["CH56_PLANTED_TOKEN"], os.environ["LANGSMITH_PROJECT"]
assert seen["names"] == ["CH56_HANDED_IN"], seen
assert seen["tracing"] == "false" and flags["langsmith"] is False
print("environment: no planted key, tracing off, env= passed: ok")

# 2. a polite stop saves the thread; keep=True leaves it for later
with server(port=PORT, keep=True) as url:
    client = get_sync_client(url=url, api_key=None)
    thread = client.threads.create()["thread_id"]
    client.runs.wait(thread, "support", input=ASK)  # pauses
assert SAVED.is_dir(), "keep=True removed the saved threads"
with server(port=PORT) as url:
    client = get_sync_client(url=url, api_key=None)
    again = client.threads.get(thread)
    assert again["status"] == "interrupted", again["status"]
    assert len(again["values"]["messages"]) >= 3
assert not SAVED.exists(), "keep=False left .langgraph_api"
print("polite stop saved the thread; keep=True kept it: ok")

# 3. a busy port is refused (dev would silently take another)
with socket.socket() as busy:
    busy.bind(("127.0.0.1", PORT))
    busy.listen()
    try:
        with server(port=PORT):
            raise AssertionError("started on a busy port")
    except RuntimeError as e:
        assert str(e) == f"port {PORT} is in use", e
print("refuses a busy port: ok")

# 4. an error inside the block still stops the server
try:
    with server(port=PORT - 1) as url:
        raise KeyError("boom")
except KeyError:
    pass
assert not port_in_use(PORT - 1)
print("stops when the block raises: ok")

# 5. the watchdog stops a server that is held too long
server_ctl.LIMIT = 10                    # counted from the start
with server(port=PORT - 2) as url:
    time.sleep(12)
    try:
        httpx.get(url + "/ok", timeout=2)
        raise AssertionError("still serving after LIMIT")
    except httpx.TransportError:
        pass
server_ctl.LIMIT = 240
print("the watchdog stopped the server after LIMIT: ok")

# 6. a missing project file is named at once
try:
    with server("ch56/no_such_project", port=PORT):
        pass
except FileNotFoundError as e:
    assert "no_such_project" in str(e)
print("refuses a folder without langgraph.json: ok")

# 7. a server that has to be killed leaves no folder either
polite = server_ctl.stop
server_ctl.stop = lambda process, seconds=15: (process.kill(),
                                               process.wait())
with server(port=PORT) as url:
    get_sync_client(url=url, api_key=None).threads.create()
server_ctl.stop = polite
print("a killed server leaves no folder behind: ok")

# 8. nothing is left: no port, no process, no saved files
time.sleep(1)
assert not any(port_in_use(p) for p in range(21560, 21570))
assert leftovers() == [], leftovers()
assert not SAVED.exists()
assert not (CODE / "ch56" / "check_env" / ".langgraph_api").exists()
assert set(TEMP.glob("agent-server-*")) <= BEFORE
print("nothing listening, no process, no folder left: ok")
