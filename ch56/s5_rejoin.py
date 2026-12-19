"""One run, two readers: the laptop goes on where the phone left."""
import time

from langgraph_sdk import get_sync_client

from ch56.server_ctl import server

ASK = {"messages": [{"role": "user", "content":
    "Please refund the dented stove of order LL-10423. "
    "My email is maya.ortiz@fernmail.example"}]}


def show(reader: str, part) -> None:
    for step, change in part.data.items():
        if step == "__interrupt__":
            asks = change[0]["value"]["action_requests"][0]
            print(reader, "waits for a person:", asks["name"])
        elif change:
            last = change["messages"][-1]
            print(reader, step, "->", last["content"][:30]
                  or [c["name"] for c in last["tool_calls"]])


with server() as url:
    client = get_sync_client(url=url, api_key=None)
    thread = client.threads.create()["thread_id"]
    run = client.runs.create(thread, "support", input=ASK,
                             stream_mode="updates",
                             stream_resumable=True)["run_id"]
    for part in client.runs.join_stream(thread, run):
        if part.event == "updates":
            show("phone ", part)
            break                        # the battery is empty
    time.sleep(2)                        # the laptop, later
    for part in client.runs.join_stream(thread, run,
                                        last_event_id=part.id):
        show("laptop", part)
    done = client.runs.wait(thread, "support", command={
        "resume": {"decisions": [{"type": "approve"}]}})
    print("laptop  answer:", done["messages"][-1]["content"][:40])
