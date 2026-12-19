"""The inbox: the threads that wait for a person; an answer."""
import time

from langgraph_sdk import get_sync_client

from ch47.local_server import local_server
from ch47.watcher import GRAPHS, thread_of


def inbox(client) -> list[tuple]:           # who waits for what
    rows = []
    for thread in client.threads.search(status="interrupted"):
        for pauses in thread["interrupts"].values():
            for ask in pauses[0]["value"]["action_requests"]:
                rows.append((thread["metadata"]["order_id"],
                             ask["name"], ask["args"]["to"]))
    return sorted(rows)


with local_server(GRAPHS, port=21474) as url:
    client = get_sync_client(url=url)
    client.runs.wait(None, "watcher", input={})
    while len(inbox(client)) < 2:
        time.sleep(0.1)
    print("inbox:", *inbox(client), sep="\n  ")
    yes = {"decisions": [{"type": "approve"}]}
    out = client.runs.wait(thread_of("LL-12006"), "parcel",
                           command={"resume": yes})
    print("LL-12006:", out["messages"][-1]["content"])
    print("inbox:", *inbox(client), sep="\n  ")
