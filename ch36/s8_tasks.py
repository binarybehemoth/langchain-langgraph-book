"""Tasks inside a node: a finished refund is not repeated when the
node runs again."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import task
from langgraph.graph import START, StateGraph
from larch import shop
from typing_extensions import TypedDict

MAYA = "maya.ortiz@fernmail.example"
CONFIG = {"configurable": {"thread_id": "LL-10423"}}


class Job(TypedDict, total=False):
    order_id: str
    refund_id: str
    message_id: str


s, ran, saver = shop.open(), [], InMemorySaver()


def one_node(node):
    builder = StateGraph(Job).add_node(node)
    builder.add_edge(START, node.__name__)
    return builder.compile(checkpointer=saver)


@task
def pay(order_id: str) -> str:
    ran.append("pay")
    return s.refund_order(order_id, 54.0, "dented")["refund_id"]

@task
def mail(refund_id: str) -> str:
    ran.append("mail")
    if ran.count("mail") == 1:
        raise ConnectionError("the mail server hung up")
    return s.send_email(MAYA, "Refund", refund_id)["message_id"]

def refund_and_mail(state: Job) -> dict:
    refund_id = pay(state["order_id"]).result()
    return {"refund_id": refund_id,
            "message_id": mail(refund_id).result()}

graph = one_node(refund_and_mail)
try:
    graph.invoke({"order_id": "LL-10423"}, CONFIG)
except ConnectionError as e:
    print(f"{e} | ran {ran}")
kept = saver.get_tuple(CONFIG).pending_writes  # by the step
print("kept:", [(c, v) for _, c, v in kept if c == "__return__"])
out = graph.invoke(None, CONFIG)
print(out["refund_id"], out["message_id"], "| ran", ran,
      "| ledger rows:", len(s.ledger("LL-10423")))
