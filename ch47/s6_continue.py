"""Stop the triage job at 120 tickets, then let it continue."""
import time

from langgraph_sdk import get_sync_client

from ch47.local_server import local_server


def count(values: dict) -> int:
    return len(values.get("done", {}) | values.get("failed", {}))


with local_server({"triage": "ch47/jobs.py:triage"},
                  port=21475) as url:
    client = get_sync_client(url=url)
    thread = client.threads.create()["thread_id"]
    run = client.runs.create(thread, "triage", input={})
    while count(client.threads.get_state(thread)["values"]) < 120:
        time.sleep(0.05)
    client.runs.cancel(thread, run["run_id"], wait=True)
    state = client.threads.get_state(thread)
    run = client.runs.get(thread, run["run_id"])
    print("run:", run["status"], "| thread:",
          client.threads.get(thread)["status"], "| kept:",
          count(state["values"]), "| next:", *state["next"])
    again = client.runs.create(thread, "triage", input=None)
    client.runs.join(thread, again["run_id"])
    history = client.threads.get_history(thread, limit=30)[::-1]
    print("checkpoints:", *(count(h["values"]) for h in history))
