"""The Gear Lab's graph, called from here: alone and as a node."""
import uuid
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.pregel.remote import RemoteException, RemoteGraph
from langgraph_sdk.errors import BadRequestError

from ch47.local_server import local_server


class Claim(TypedDict, total=False):
    sku: str
    fault: str
    verdict: str
    reply: str


def reply(state: Claim) -> dict:
    return {"reply": "Gear Lab: " + state["verdict"]}


CASE = {"sku": "STV-3310", "fault": "igniter does not click"}
with local_server({"lab": "ch48/lab.py:lab"}, port=21480) as url:
    lab = RemoteGraph("lab", url=url, api_key=None)  # a client
    print("alone:", lab.invoke(CASE)["verdict"])
    app = (StateGraph(Claim).add_node("lab", lab).add_node(reply)
           .add_edge(START, "lab").add_edge("lab", "reply")
           .add_edge("reply", END)
           .compile(checkpointer=InMemorySaver()))
    for thread, fault in ((uuid.uuid4(), CASE["fault"]),
                          ("c1", CASE["fault"]),
                          (uuid.uuid4(), "bench test")):
        config = {"configurable": {"thread_id": str(thread)}}
        try:
            for ns, update in app.stream(
                    {**CASE, "fault": fault}, config,
                    stream_mode="updates", subgraphs=True):
                where = ns[0].split(":")[0] if ns else "here"
                print(f"  {where:5} {list(update)}")
        except BadRequestError as e:
            print("BadRequestError:", e)
        except RemoteException as e:
            print("RemoteException:", *e.args[0].values())
