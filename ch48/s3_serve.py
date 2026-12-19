"""The shop's order desk on the server is an A2A agent already."""
import json
import re

import httpx
from langgraph_sdk import get_sync_client

from ch21.support_agent import build_agent
from ch47.local_server import local_server
from ch48.s3_ask_carrier import send, words
from larch.models import call, scripted
from larch.shop.tools import make_tools


def clerk(turn):                 # the scripted model's rule
    order = re.search(r"LL-\d{5}", turn.last_human)[0]
    if not turn.tool_results:
        return call("get_order", order_id=order)
    return f"{order} is ours; a new label is fine with us."


desk = build_agent(scripted(clerk, loop=True), name="desk",
                   tools=make_tools(names=("get_order",)))
ABOUT = {"name": "Larch order desk",
         "description": "Answers carriers about our orders."}


def partner_reads(url: str) -> None:
    client = get_sync_client(url=url, api_key=None)
    me = client.assistants.search()[0]["assistant_id"]
    client.assistants.update(me, **ABOUT)      # for the card
    card = httpx.get(f"{url}/a2a/{me}/.well-known/"
                     "agent-card.json").json()
    print("  card:", " | ".join(card[k] for k in ABOUT))
    job = send(card["url"], "May we relabel LL-12006's parcel?")
    print("  answer:", words(job))
    for part in [p for m in job["history"]
                 for p in m["parts"] if "data" in p]:
        for result in part["data"]["tool_results"]:
            seen = json.loads(result["content"])
            print(f"  {result['name']}: {len(seen)} fields, "
                  f"e.g. {seen['email']}")


def main() -> None:
    for allow in (None, "track_shipment"):     # tool names
        env = ({"A2A_ALLOWED_TOOL_CALL_RESULTS": allow}
               if allow else {})
        print("tool results allowed:", allow or "all")
        with local_server({"desk": "ch48/s3_serve.py:desk"},
                          port=21483, env=env) as url:
            partner_reads(url)


if __name__ == "__main__":
    main()
