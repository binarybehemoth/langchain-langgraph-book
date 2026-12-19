"""The parcel watcher and the parcel agent, for a local server."""
import re
from datetime import timedelta
from typing import TypedDict
from uuid import NAMESPACE_URL, uuid5

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.graph import END, START, StateGraph
from langgraph_sdk import get_client
from langgraph_sdk.errors import ConflictError

from ch21.support_agent import build_agent
from larch import clock, shop
from larch.models import call, scripted

GRAPHS = {"watcher": "ch47/watcher.py:watcher",
          "parcel": "ch47/watcher.py:parcel"}
STUCK = """SELECT s.order_id, o.email FROM shipments s
JOIN orders o USING (order_id)
JOIN shipment_events e USING (order_id)
WHERE s.delivered_at IS NULL AND s.eta < ?
GROUP BY s.order_id HAVING max(e.time) < ?"""


class Watch(TypedDict):
    stuck: list[dict]


def thread_of(order_id: str) -> str:
    """One thread per parcel, found again from its order id."""
    return str(uuid5(NAMESPACE_URL, f"parcel:{order_id}"))


def look(state: Watch) -> dict:             # SQL, no model
    now = clock.now()
    quiet = now - timedelta(days=5)
    return {"stuck": shop.default().query(
        STUCK, now.date().isoformat(), quiet.isoformat())}


async def hand_over(state: Watch) -> dict:
    client = get_client()                   # this same server
    for row in state["stuck"]:
        order = row["order_id"]
        thread = thread_of(order)           # same id every day
        try:
            await client.threads.create(
                thread_id=thread, metadata={"order_id": order})
        except ConflictError:
            continue                        # already on a desk
        text = f"Stuck parcel: order {order}, {row['email']}."
        await client.runs.create(thread, "parcel", input={
            "messages": [{"role": "user", "content": text}]})
    return {}


g = StateGraph(Watch)
g.add_node("look", look)
g.add_node("hand_over", hand_over)
g.add_edge(START, "look")
g.add_edge("look", "hand_over")
g.add_edge("hand_over", END)
watcher = g.compile(name="watcher")


def desk(turn):
    """The scripted parcel agent: track, file a trace, write."""
    text = turn.last_human
    if "Carrier event" in text:
        return "Noted the carrier's news; nothing to send."
    order_id = re.search(r"LL-\d{5}", text)[0]
    email = re.search(r"\S+@\S+\.example", text)[0]
    done = [m.name for m in turn.since_human()
            if m.type == "tool"]
    if "track_shipment" not in done:
        return call("track_shipment", order_id=order_id)
    if "create_ticket" not in done:
        return call("create_ticket", email=email, priority="high",
                    subject=f"Carrier trace for {order_id}",
                    body="No scan for five days; trace it.")
    if "send_email" not in done:
        return call("send_email", to=email,
                    subject=f"Your order {order_id}",
                    body="We asked the carrier to trace your "
                         "parcel (up to 3 business days).")
    last = turn.tool_results[-1]
    if last.status == "error":              # the reviewer said no
        return "Trace filed; no email sent: " + last.content
    return "Trace filed and customer told."


parcel = build_agent(
    scripted(desk, loop=True), name="parcel",
    middleware=[HumanInTheLoopMiddleware({"send_email": True})])
