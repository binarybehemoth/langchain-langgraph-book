"""A node sends a card for the page, not only words."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from typing import Annotated

from langchain.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.ui import (AnyUIMessage, push_ui_message,
                                ui_message_reducer)

import larch
from larch import shop


class State(MessagesState):
    ui: Annotated[list[AnyUIMessage], ui_message_reducer]


def answer(state: State) -> dict:
    order = shop.default().get_order("LL-12006")
    message = AIMessage(f"Your order is {order['status']}.",
                        id="msg-1")
    push_ui_message("order_card", {"order_id": order["order_id"],
                                   "status": order["status"]},
                    id="card-1", message=message)
    return {"messages": [message]}


larch.reset()
graph = StateGraph(State).add_node(answer)
graph = graph.add_edge(START, "answer").compile()
ask = {"messages": [("user", "Where is my order LL-12006?")]}
for part in graph.stream(ask, stream_mode=["custom", "values"],
                         version="v2"):
    if part["type"] == "custom":
        card = part["data"]
        print("custom", card["type"], card["name"], "for",
              card["metadata"]["message_id"])
        print("  props", card["props"])
print("state ui:", [(c["id"], c["name"])
                    for c in part["data"]["ui"]])
