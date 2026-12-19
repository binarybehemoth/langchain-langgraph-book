"""Carrier events over HTTP: signed, taken once, passed on."""
import hashlib
import hmac
import json
from uuid import NAMESPACE_URL, uuid5

from fastapi import FastAPI, Header, HTTPException, Request
from langgraph_sdk import get_client
from langgraph_sdk.errors import ConflictError

from ch47.watcher import thread_of

SECRET = b"shared-with-the-carrier"         # from a vault in life
app = FastAPI()


def sign(body: bytes) -> str:
    return hmac.new(SECRET, body, hashlib.sha256).hexdigest()


@app.post("/carrier")
async def carrier(request: Request, x_signature: str = Header()):
    body = await request.body()
    if not hmac.compare_digest(sign(body), x_signature):
        raise HTTPException(401, "bad signature")
    event = json.loads(body)                # only now is it read
    client = get_client(url=app.state.server)
    receipt = str(uuid5(NAMESPACE_URL, f"event:{event['id']}"))
    try:                                    # an atomic receipt
        await client.threads.create(thread_id=receipt)
    except ConflictError:
        return {"status": "seen before"}
    thread = thread_of(event["order_id"])
    news = f"Carrier event: {event['text']}"
    status = (await client.threads.get(thread))["status"]
    if status == "interrupted":             # answer the question
        no = {"decisions": [{"type": "reject", "message": news}]}
        todo = {"command": {"resume": no}}
    else:
        todo = {"input": {"messages": [
            {"role": "user", "content": news}]}}
    await client.runs.create(thread, "parcel", **todo)
    return {"status": "passed on"}


if __name__ == "__main__":
    import time
    from textwrap import fill

    from fastapi.testclient import TestClient
    from langgraph_sdk import get_sync_client

    from ch47.local_server import local_server
    from ch47.watcher import GRAPHS
    with local_server(GRAPHS, port=21473) as url:
        app.state.server = url
        server = get_sync_client(url=url)
        server.runs.wait(None, "watcher", input={})
        paused = {"status": "interrupted"}
        for _ in range(300):                # at most 30 s
            if len(server.threads.search(**paused)) == 2:
                break                       # both parcels wait
            time.sleep(0.1)
        web = TestClient(app)
        body = json.dumps({"id": "ev-881", "order_id": "LL-11958",
                           "text": "scanned in Memphis"}).encode()
        bad = web.post("/carrier", content=body,
                       headers={"x-signature": "0" * 64})
        print("forged:", bad.status_code, bad.json()["detail"])
        for _ in range(2):
            ok = web.post("/carrier", content=body,
                          headers={"x-signature": sign(body)})
            print("signed:", ok.status_code, ok.json()["status"])
        thread = thread_of("LL-11958")
        last = server.runs.list(thread)[0]  # the newest run
        out = server.runs.join(thread, last["run_id"])
        print(fill("LL-11958: " + out["messages"][-1]["content"],
                   66, subsequent_indent="  "))
