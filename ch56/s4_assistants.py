"""One graph, two assistants: the same wish under two policies,
a new version without a release, and a rollback."""
from langgraph_sdk import get_sync_client

from ch56.server_ctl import server

ASK = {"messages": [{"role": "user", "content":
    "Please refund the dented stove of order LL-10423. "
    "My email is maya.ortiz@fernmail.example"}]}


def ask(client, assistant: str) -> str:
    """Maya's wish on a new thread; did it wait for a person?"""
    thread = client.threads.create()["thread_id"]
    client.runs.wait(thread, assistant, input=ASK)
    status = client.threads.get(thread)["status"]
    return {"interrupted": "waits for a person",
            "idle": "refunded at once"}[status]


with server() as url:
    client = get_sync_client(url=url, api_key=None)
    print("support           ", ask(client, "support"))
    holiday = client.assistants.create(
        "support", name="holiday",
        context={"free_up_to": 60})["assistant_id"]
    print("holiday, version 1", ask(client, holiday))
    client.assistants.update(holiday, context={"free_up_to": 20})
    print("holiday, version 2", ask(client, holiday))
    back = client.assistants.set_latest(holiday, 1)
    print("set_latest(1)     ", back["version"], back["context"])
    first = client.assistants.get_versions(holiday)[-1]
    back = client.assistants.update(holiday,
                                    context=first["context"])
    print("update to v1's    ", back["version"], back["context"])
