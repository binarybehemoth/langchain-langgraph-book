"""Runs in the background of the service, drained on shutdown.

POST /refunds/LL-10423 starts the refund workflow of 36.3 in an
asyncio task and answers 202 at once; every step of the workflow
takes 0.5 s (its hook sleeps). 0.1 s later the server is told to
stop. The lifespan asks every active run to drain; a new start
then continues the thread from where it stopped.
"""
import asyncio
import time
from contextlib import asynccontextmanager

import httpx
import larch
from ch36 import refund_flow
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import RunControl
from larch import shop

from ch55.serve import running

SAVER = InMemorySaver()           # a file or a database in life
active: dict[asyncio.Task, RunControl] = {}


def launch(graph, value: dict, config: dict) -> None:
    """Run in the background; keep a reference and a control."""
    control = RunControl()
    task = asyncio.create_task(graph.ainvoke(
        value, config, control=control))
    active[task] = control        # the loop keeps a weak one only
    task.add_done_callback(active.pop)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = refund_flow.build(
        hook=lambda point: time.sleep(0.5), checkpointer=SAVER)
    yield                                  # serving
    for control in active.values():        # told to stop
        control.request_drain("shutdown")
    done = await asyncio.gather(*active, return_exceptions=True)
    print("drained:", [type(d).__name__ for d in done])


app = FastAPI(lifespan=lifespan)


@app.post("/refunds/{order_id}", status_code=202)
async def refund(order_id: str) -> dict:
    launch(app.state.graph, refund_flow.S6,
           {"configurable": {"thread_id": order_id}})
    return {"status": "accepted"}


larch.reset()
CONFIG = {"configurable": {"thread_id": "LL-10423"}}
with httpx.Client() as http, running(app, 21552) as url:
    reply = http.post(f"{url}/refunds/LL-10423")
    print(reply.status_code, reply.json())
    time.sleep(0.1)
    stop = time.perf_counter()
print(f"stopped in {time.perf_counter() - stop:.1f} s,"
      f" waits at {app.state.graph.get_state(CONFIG).next}")
again = refund_flow.build(checkpointer=SAVER)   # the next start
log = asyncio.run(again.ainvoke(None, CONFIG))["log"]
paid = shop.default().ledger("LL-10423")
print(f"log {log}, refunds {len(paid)},"
      f" mails {len(shop.default().outbox())}")
