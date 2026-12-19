"""Start and stop a local Agent Server for a listing.

with server() as url:                  # the project ch56/server
    client = get_sync_client(url=url, api_key=None)

Chapters 57, 58, 59 and 63 import it. One server per project
folder at a time: the server keeps its files in the folder.
"""
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from ch47.local_server import QUIET, SECRET

CODE = Path(__file__).resolve().parents[1]      # the folder that holds larch
WINDOWS = sys.platform == "win32"
LIMIT = 240     # seconds; then the server is stopped in any case


def clean_environment(extra=None) -> dict:
    """The caller's variables without tracing settings and
    without anything named like a credential; then `extra`."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LANGSMITH_", "LANGCHAIN_"))
           and not any(word in k.upper() for word in SECRET)}
    env |= QUIET | {"PYTHONPATH": str(CODE)}
    return env | (extra or {})


def port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


@contextmanager
def server(folder="ch56/server", *, port=21560, jobs=10,
           config="langgraph.json", env=None, keep=False,
           log=None):
    """Run `langgraph dev` in `folder` and yield its URL.

    folder: the project, relative to the folder that holds larch, or absolute;
    jobs: runs at once; config: the file in the folder; env:
    more variables for the server; keep: leave .langgraph_api
    (the saved threads) for the next start; log: file for the
    server's output (default: a temporary file).
    """
    folder = Path(folder)
    if not folder.is_absolute():
        folder = CODE / folder
    folder = folder.resolve()
    if not (folder / config).is_file():
        raise FileNotFoundError(folder / config)
    if port_in_use(port):             # dev would take another
        raise RuntimeError(f"port {port} is in use")
    command = [sys.executable, "-m", "langgraph_cli", "dev",
               "--config", config, "--host", "127.0.0.1",
               "--port", str(port), "--n-jobs-per-worker",
               str(jobs), "--no-browser", "--no-reload"]
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
             if WINDOWS else {"start_new_session": True})
    url = f"http://127.0.0.1:{port}"
    temp = Path(tempfile.mkdtemp(prefix="agent-server-"))
    log = Path(log or temp / "server.log")
    out = log.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command, cwd=folder, env=clean_environment(env),
            stdout=out, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, **group)
        watchdog = threading.Timer(LIMIT, stop, (process,))
        watchdog.daemon = True
        watchdog.start()
        try:
            wait_until_up(url, process, log)
            yield url
        finally:
            watchdog.cancel()
            stop(process)
    finally:
        out.close()
        for _ in range(50):           # Windows frees files late
            if not keep:
                shutil.rmtree(folder / ".langgraph_api",
                              ignore_errors=True)
            shutil.rmtree(temp, ignore_errors=True)
            if not temp.exists() and (
                    keep or not (folder / ".langgraph_api").exists()):
                break
            time.sleep(0.1)


def wait_until_up(url, process, log, seconds=60) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = log.read_text("utf-8", errors="replace")
            raise RuntimeError("the server stopped:\n" + tail[-1500:])
        try:
            if httpx.get(url + "/ok", timeout=2).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    stop(process)
    raise RuntimeError(f"no answer from {url} within {seconds} s")


def stop(process, seconds=15) -> None:
    """Ask first (a server that is asked saves its threads),
    kill only if it does not end within `seconds`."""
    if process.poll() is not None:
        return
    ask = signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGINT
    try:
        if WINDOWS:
            process.send_signal(ask)
        else:
            os.killpg(process.pid, ask)
        process.wait(timeout=seconds)
    except (OSError, subprocess.TimeoutExpired):
        process.kill()
        process.wait()
