"""What the server tells a monitor after one question (S1)."""
import httpx
from langgraph_sdk import get_sync_client

from ch56.server_ctl import server

S1 = {"messages": [{"role": "user", "content": "Where is my order"
                    " LL-12006? sofia.brandt@mailhaven.example"}]}

with server(port=21572, jobs=2) as url:
    client = get_sync_client(url=url, api_key=None)
    thread = client.threads.create()["thread_id"]
    client.runs.wait(thread, "support", input=S1)
    print("/ok", httpx.get(url + "/ok").json())
    stats = httpx.get(url + "/metrics?format=json").json()
    for part in ("queue", "workers"):
        for key, value in stats[part].items():
            print(f"  {part:8} {key:41} {value}")
    for row in stats["api"]["http_requests_total"]:
        print("  api     ", *row.values())
    text = httpx.get(url + "/metrics").text      # Prometheus
    for line in text.splitlines():
        if line.startswith("# TYPE lg_"):
            print(line.removeprefix("# TYPE "))
