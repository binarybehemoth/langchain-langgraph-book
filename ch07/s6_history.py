"""Maya Ortiz's conversation of scenario S8 as message objects.

A system message (id "s") and four turns about four of her orders.
Turn i is a question (id "h<i>"), an AI tool call (id "a<i>", call
id "c<i>"), the tool's result (id "t<i>") and the answer (id "f<i>").
The statuses are those of the shop's database.
"""
import json

from langchain.messages import (AIMessage, HumanMessage,
                                SystemMessage, ToolMessage)

ORDERS = {"LL-10187": "delivered", "LL-10652": "delivered",
          "LL-11090": "cancelled", "LL-10423": "delivered"}


def maya_history():
    """17 messages: s, then h1 a1 t1 f1 ... h4 a4 t4 f4."""
    msgs = [SystemMessage("You are the shop assistant of "
                          "Larch & Lantern.", id="s")]
    for i, (oid, status) in enumerate(ORDERS.items(), 1):
        call = {"name": "track_shipment", "id": f"c{i}",
                "args": {"order_id": oid}}
        result = json.dumps({"order_id": oid, "status": status})
        msgs += [
            HumanMessage(f"Where is my order {oid}?", id=f"h{i}"),
            AIMessage("", tool_calls=[call], id=f"a{i}"),
            ToolMessage(result, tool_call_id=f"c{i}", id=f"t{i}"),
            AIMessage(f"Order {oid} is {status}.", id=f"f{i}"),
        ]
    return msgs


def ids(messages):
    """The ids of a list of messages, as one line."""
    return " ".join(m.id for m in messages)
