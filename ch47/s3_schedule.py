"""A schedule for the watcher, and a fast one to see it work."""
import time
from collections import Counter

from langgraph_sdk import get_sync_client

from ch47.local_server import local_server
from ch47.watcher import GRAPHS

with local_server(GRAPHS, port=21472,
                  env={"CRON_SCHEDULER_SLEEP_TIME": "1"}) as url:
    client = get_sync_client(url=url)
    daily = client.crons.create(
        "watcher", schedule="0 7 * * 1-6", input={},
        timezone="America/Los_Angeles")
    print("next run:", daily["next_run_date"][11:16], "UTC |",
          "after a run:", daily["on_run_completed"])
    fast = client.crons.create(             # demonstration only
        "watcher", schedule="* * * * * */3", input={},
        on_run_completed="keep")
    time.sleep(8)
    for cron in (fast, daily):
        client.crons.delete(cron["cron_id"])
    threads = client.threads.search(limit=50)
    graph = Counter(t["metadata"]["graph_id"] for t in threads)
    print("schedules left:", client.crons.count(),
          "| watcher runs >= 2:", graph["watcher"] >= 2,
          "| parcel threads:", graph["parcel"])
