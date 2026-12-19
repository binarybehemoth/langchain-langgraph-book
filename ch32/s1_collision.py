import textwrap

from typing_extensions import TypedDict

import larch
from langgraph.errors import InvalidUpdateError
from langgraph.graph import START, StateGraph
from larch import shop


class Answer(TypedDict, total=False):
    question: str
    found: list[str]              # a plain key: no rule

def read_order(state: Answer) -> dict:
    t = shop.track_shipment("LL-12006")
    return {"found": [f"LL-12006 {t['status']}, no scan for "
                      f"{t['days_since_last_event']} days"]}

def read_policy(state: Answer) -> dict:
    hit = shop.search_handbook("parcel no scan late", k=1)[0]
    return {"found": [f"{hit['id']} {hit['title']}"]}

def fan_out(schema, *nodes, checkpointer=None):
    builder = StateGraph(schema)
    for node in nodes:
        builder.add_node(node)
        builder.add_edge(START, node.__name__)  # all in step 1
    return builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    larch.reset()
    graph = fan_out(Answer, read_order, read_policy)
    try:
        graph.invoke({"question": "Where is LL-12006?"})
    except InvalidUpdateError as e:
        message, link = str(e).splitlines()
        print(textwrap.fill(message, 62))
        print("code:", link.rsplit("/", 1)[1])
    print("service calls made:", len(shop.default().audit()))
