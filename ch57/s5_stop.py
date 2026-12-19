"""A release while a run is in flight: stop, start, look."""
import time
from pathlib import Path

from langgraph_sdk import get_sync_client

from ch56.server_ctl import server

HERE = Path(__file__).parent / "flight"
EFFECTS = HERE / "effects.txt"
EFFECTS.write_text("")


def look(client, when: str) -> None:
    run = client.runs.get(thread, run_id)["status"]
    state = client.threads.get_state(thread)
    print(f"{when:6} {run:7} next {str(state['next']):8}"
          f"  {' '.join(EFFECTS.read_text().split())}")


with server(HERE, port=21571, keep=True) as url:    # version 1
    client = get_sync_client(url=url, api_key=None)
    thread = client.threads.create()["thread_id"]
    run = client.runs.create(thread, "two", input={})
    run_id = run["run_id"]
    time.sleep(1.5)                  # pay done, mail running
    look(client, "before")
with server(HERE, port=21571) as url:               # version 2
    client = get_sync_client(url=url, api_key=None)
    look(client, "after")
    client.runs.join(thread, run_id)
    look(client, "end")
