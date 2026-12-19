"""Two values in the wrong place, then each value in its place."""
import operator
from dataclasses import FrozenInstanceError, dataclass
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

MAYA = "maya.ortiz@fernmail.example"


@dataclass(frozen=True)
class Desk:                         # runtime context: never saved
    customer: str                   # who is signed in
    refunds: int = 0                # WRONG: a counter

class Job(TypedDict, total=False):  # state: saved after each step
    order_id: str
    refunds: Annotated[int, operator.add]   # right: a counter

def wrong(state: Job, config: RunnableConfig,
          runtime: Runtime[Desk]):
    customer = config["configurable"]["customer"]     # WRONG
    runtime.context.refunds += 1

def right(state: Job, runtime: Runtime[Desk]):
    customer = runtime.context.customer
    return {"refunds": 1}

saver = InMemorySaver()
for node, extra in (wrong, {"customer": MAYA}), (right, {}):
    cfg = {"configurable": {"thread_id": node.__name__, **extra}}
    graph = (StateGraph(Job, context_schema=Desk).add_node(node)
             .add_edge(START, node.__name__)
             .compile(checkpointer=saver))
    try:
        out = graph.invoke({"order_id": "LL-10423"}, cfg,
                           context=Desk(MAYA))
        print(node.__name__, out)
    except FrozenInstanceError as e:
        print(node.__name__, type(e).__name__, e)
    copies = [c.metadata.get("customer") for c in saver.list(cfg)]
    print("  checkpoints with the email:", copies.count(MAYA))
