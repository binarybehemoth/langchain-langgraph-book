"""The experiment of 55.4 on the Agent Server: two messages, one
thread, four values of multitask_strategy."""
import asyncio

import httpx
from deepagents.middleware.patch_tool_calls import (
    PatchToolCallsMiddleware)
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph_sdk import get_client
from langgraph_sdk.errors import ConflictError
from larch import shop
from larch.models import get_model

from ch05.s1_task import SYSTEM
from ch47.local_server import local_server


@tool
async def track_shipment(order_id: str) -> dict:
    """Track an order's parcel: carrier, status, scans, ETA."""
    await asyncio.sleep(0.5)                # a slow carrier
    return await asyncio.to_thread(shop.track_shipment, order_id)


tracker = create_agent(get_model(), [track_shipment],
                       system_prompt=SYSTEM)
patched = create_agent(get_model(), [track_shipment],
                       system_prompt=SYSTEM,
                       middleware=[PatchToolCallsMiddleware()])


def letters(messages: list[dict]) -> tuple[int, str]:
    """Open tool calls, and the thread as H, C, T, E, A."""
    out, asked, answered = [], set(), set()
    for m in messages:
        calls = m.get("tool_calls") or []
        asked |= {c["id"] for c in calls}
        if m["type"] == "tool":
            answered.add(m["tool_call_id"])
            out.append("E" if m.get("status") == "error" else "T")
        else:
            out.append({"human": "H", "ai": "CA"[not calls]}[m["type"]])
    return len(asked - answered), " ".join(out)


async def trial(client, rule: str, graph="tracker") -> None:
    tid = (await client.threads.create())["thread_id"]
    ids = []
    for text in ("Where is my order LL-12006?",
                 "Sorry, I meant LL-10423. Where is it?"):
        while ids and (await client.threads.get_state(tid)
                       )["next"] != ["tools"]:
            await asyncio.sleep(0.02)       # the carrier is asked
        try:
            ids.append((await client.runs.create(
                tid, graph, multitask_strategy=rule,
                input={"messages": [("user", text)]}))["run_id"])
        except ConflictError:
            ids.append(None)
    for run in filter(None, ids):
        try:
            await client.runs.join(tid, run)    # until it ends
        except httpx.HTTPStatusError as gone:
            print("  join:", gone.response.status_code)
    known = {r["run_id"]: r["status"]
             for r in await client.runs.list(tid)}
    status = [known.get(r, "deleted") if r else "HTTP 409"
              for r in ids]
    state = await client.threads.get_state(tid)
    open_calls, thread = letters(state["values"]["messages"])
    rule = rule if graph == "tracker" else graph
    print(f"{rule:9}  {status[0]:11} {status[1]:9} {open_calls:4}"
          f"  {thread}")


async def main(url: str) -> None:
    client = get_client(url=url, api_key=None)
    print("rule       first       second    open  thread")
    for rule in ("reject", "enqueue", "interrupt", "rollback"):
        await trial(client, rule)
    await trial(client, "interrupt", "patched")


if __name__ == "__main__":
    with local_server({"tracker": "ch56/s6_double.py:tracker",
                       "patched": "ch56/s6_double.py:patched"},
                      port=21561) as url:
        asyncio.run(main(url))
