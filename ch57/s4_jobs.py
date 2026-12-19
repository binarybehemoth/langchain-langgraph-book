"""Twelve customers at once, with one, four and twelve jobs."""
import asyncio
import time

import httpx
from langgraph.graph import START, MessagesState, StateGraph
from langgraph_sdk import get_sync_client

from ch47.local_server import local_server


async def answer(state: MessagesState) -> dict:
    await asyncio.sleep(0.5)             # stands for a model call
    return {"messages": [("ai", "Your parcel is in Leipzig.")]}


slow = StateGraph(MessagesState).add_node(answer)
slow = slow.add_edge(START, "answer").compile()

ASK = {"messages": [{"role": "user", "content": "Where is it?"}]}


def measure(jobs: int) -> None:
    graphs = {"slow": "ch57/s4_jobs.py:slow"}
    with local_server(graphs, port=21570, jobs=jobs) as url:
        client = get_sync_client(url=url, api_key=None)
        start, worst = time.perf_counter(), 0.0
        for _ in range(12):
            thread = client.threads.create()
            client.runs.create(thread["thread_id"], "slow",
                               input=ASK)
        while True:
            queue = httpx.get(url + "/metrics?format=json")
            queue = queue.json()["queue"]
            if queue["n_pending"] + queue["n_running"] == 0:
                break
            wait = queue["pending_runs_wait_time_max_secs"]
            worst = max(worst, wait or 0.0)
            time.sleep(0.1)
        took = time.perf_counter() - start
        print(f"jobs={jobs:2}: 12 runs in {took:4.1f} s,"
              f" longest wait in the queue {worst:3.1f} s")


if __name__ == "__main__":
    for jobs in (1, 4, 12):
        measure(jobs)
