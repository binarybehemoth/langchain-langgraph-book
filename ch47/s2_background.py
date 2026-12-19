"""The triage job as a background run on a local Agent Server."""
import time
from importlib.metadata import version

from langgraph_sdk import get_sync_client

from ch47.local_server import local_server

print(*(f"{p} {version(p)}" for p in
        ("langgraph-cli", "langgraph-api", "langgraph-sdk")))
with local_server({"triage": "ch47/jobs.py:triage"},
                  port=21470) as url:
    client = get_sync_client(url=url)
    thread = client.threads.create()["thread_id"]
    start = time.monotonic()
    run = client.runs.create(thread, "triage", input={})
    print(run["status"], "| back within 0.5 s:",
          time.monotonic() - start < 0.5)
    seen = [run["status"]]
    while seen[-1] in ("pending", "running"):
        time.sleep(0.2)
        status = client.runs.get(thread, run["run_id"])["status"]
        if status != seen[-1]:
            seen.append(status)
    print(" -> ".join(seen))
    out = client.runs.join(thread, run["run_id"])
    print("labeled", len(out["done"]), "| failed",
          len(out["failed"]))
