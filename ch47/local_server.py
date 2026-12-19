"""Run graphs on a local Agent Server while a listing runs.

with local_server({"job": "ch47/jobs.py:job"}, port=21470) as url:
    client = get_sync_client(url=url)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

CODE = Path(__file__).resolve().parents[1]      # the folder that holds larch
QUIET = {"PYTHONUTF8": "1", "LANGSMITH_TRACING": "false",
         "LANGGRAPH_NO_VERSION_CHECK": "true",
         "LANGGRAPH_CLI_NO_ANALYTICS": "1"}
SECRET = ("KEY", "TOKEN", "SECRET", "PASSWORD")
LIMIT = 240      # seconds; a listing that hangs cannot keep the server


def _clean(environ):
    """No tracing settings and no credentials reach the server."""
    return {k: v for k, v in environ.items()
            if not k.startswith(("LANGSMITH_", "LANGCHAIN_"))
            and not any(word in k.upper() for word in SECRET)}


@contextmanager
def local_server(graphs, *, port, jobs=4, env=None, **config):
    """Start `langgraph dev`, yield its URL, stop it at the end.

    graphs: name -> "chNN/file.py:variable"; jobs: runs at once;
    env: more variables; config: more langgraph.json keys.
    """
    home = Path(tempfile.mkdtemp(prefix="agent-server-"))
    config["dependencies"] = ["."]
    config["graphs"] = {name: f"{CODE.as_posix()}/{spec}"
                        for name, spec in graphs.items()}
    (home / "langgraph.json").write_text(json.dumps(config))
    env = (_clean(os.environ) | QUIET | {"PYTHONPATH": str(CODE)}
           | (env or {}))
    log = open(home / "server.log", "w+", encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, "-m", "langgraph_cli", "dev",
         "--host", "127.0.0.1", "--port", str(port),
         "--no-browser", "--no-reload",
         "--n-jobs-per-worker", str(jobs)],
        cwd=home, stdout=log, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}"
    watchdog = threading.Timer(LIMIT, server.terminate)
    watchdog.daemon = True
    watchdog.start()
    try:
        for _ in range(300):                 # at most a minute
            if server.poll() is not None:
                log.seek(0)
                raise RuntimeError(log.read()[-1500:])
            try:
                httpx.get(url + "/ok").raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            raise RuntimeError("the server did not start in a minute")
        yield url
    finally:
        watchdog.cancel()
        server.terminate()
        server.wait(15)
        log.close()
        for _ in range(50):     # Windows frees the log a bit late
            shutil.rmtree(home, ignore_errors=True)
            if not home.exists():
                break
            time.sleep(0.1)
