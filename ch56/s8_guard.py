"""The same six calls against two sets of rules."""
import time

import httpx
import jwt
from langgraph_sdk import get_sync_client
from langgraph_sdk.errors import APIStatusError

from ch56.server.auth import KEY
from ch56.server_ctl import server

ASK = {"messages": [{"role": "user", "content":
    "Please refund the dented stove of order LL-10423. "
    "My email is maya.ortiz@fernmail.example"}]}
YES = {"resume": {"decisions": [{"type": "approve"}]}}


def sign_in(url: str, name: str, role: str = "customer"):
    """A client with a test token, signed with the made-up KEY."""
    token = jwt.encode({"sub": name, "role": role, "aud": "support",
                        "exp": int(time.time()) + 3600}, KEY, "HS256")
    return get_sync_client(url=url, api_key=None, headers={
        "Authorization": f"Bearer {token}"})


def replay(client, threads: list[str]):
    """Run a paid refund again, from the checkpoint before it."""
    paid = next(t for t in threads
                if client.threads.get(t)["status"] == "idle")
    point = next(h["checkpoint"]["checkpoint_id"]
                 for h in client.threads.get_history(paid)
                 if h["next"] == ["tools"])
    return client.runs.wait(paid, "support", checkpoint_id=point)


def trial(url: str) -> dict[str, str]:
    maya, jonah = sign_in(url, "maya"), sign_in(url, "jonah")
    lena = sign_in(url, "ST-03", "supervisor")
    nobody = get_sync_client(url=url, api_key=None)
    one, two, new = (maya.threads.create()["thread_id"]
                     for _ in range(3))
    for thread in (one, two):                     # both wait now
        maya.runs.wait(thread, "support", input=ASK)
    calls = {
        "nobody lists threads": lambda: nobody.threads.search(),
        "Jonah reads Maya's thread":
            lambda: jonah.threads.get_state(one),
        "Maya approves her refund":
            lambda: maya.runs.wait(one, "support", command=YES),
        "Maya raises her own limit":
            lambda: maya.runs.wait(new, "support", input=ASK,
                                   context={"free_up_to": 999}),
        "a supervisor approves":
            lambda: lena.runs.wait(two, "support", command=YES),
        "Maya replays the payment":
            lambda: replay(maya, [one, two])}
    results = {}
    for what, call in calls.items():
        try:
            call()
            results[what] = "done"
        except (APIStatusError, httpx.HTTPStatusError) as problem:
            results[what] = f"HTTP {problem.response.status_code}"
    for name, client in (("maya", maya), ("ST-03", lena)):
        try:                                   # the route of web.py
            page = client.http.get("/shop/inbox")
        except APIStatusError as problem:
            page = f"HTTP {problem.response.status_code}"
        results[f"inbox for {name}"] = page
    return results


first, final = [], []
for config, column in (("naive.json", first), ("guarded.json", final)):
    with server(config=config) as url:
        column.append(trial(url))
print(f"{'':26} {'first rules':12} final rules")
for what, before in first[0].items():
    if not what.startswith("inbox"):
        print(f"{what:26} {before:12} {final[0][what]}")
for what in ("inbox for maya", "inbox for ST-03"):
    print(f"{what}: {final[0][what]}")
