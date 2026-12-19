"""The server calls back when a run ends: a secret header, three
fields, and three tries for a receiver that is down."""
import time

from fastapi import FastAPI, Header, HTTPException, Response
from langgraph_sdk import get_sync_client

from ch36.refund_flow import S3, S6
from ch55.serve import running
from ch56.server_ctl import server

KEY = "made-up-in-this-listing"           # shared with the server
desk, notices, tries = FastAPI(), {}, []


@desk.post("/runs-ended")
def ended(notice: dict, authorization: str = Header("")):
    if authorization != f"Bearer {KEY}":
        raise HTTPException(401)            # not from our server
    notices[notice["thread_id"]] = notice


@desk.post("/down")
def down() -> Response:                     # a receiver that is ill
    tries.append(time.monotonic())
    return Response(status_code=503)


ORDERS = {"S6": S6, "S3": S3, "LL-99999": {"order_id": "LL-99999",
                                           "sku": "TNT-2041"}}
with (running(desk, 21563) as hook,
      server(config="hooks.json", env={"LG_WEBHOOK_KEY": KEY})
      as url):
    client = get_sync_client(url=url, api_key=None)
    threads = {}
    for name, order in ORDERS.items():
        thread = client.threads.create()["thread_id"]
        client.runs.create(thread, "refunds", input=order,
                           webhook=f"{hook}/runs-ended")
        threads[name] = thread
    client.runs.wait(None, "refunds", input=S3,
                     webhook=f"{hook}/down")
    time.sleep(9)                           # 3 tries take < 6 s
    print("order     sent     fields                  thread")
    for name, thread in threads.items():
        notice = notices[thread]
        state = client.threads.get(thread)["status"]
        if "error" in notice:
            state += f" ({notice['error']['error']})"
        print(f"{name:9} {notice['status']:8}",
              f"{' '.join(sorted(notice)):23} {state}")
print("receiver down:", len(tries), "calls, all within 6 s:",
      tries[-1] - tries[0] < 6)
