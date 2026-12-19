"""What a node finds in its configuration, and what became of
config_schema."""
import warnings
from textwrap import fill

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict


class Job(TypedDict, total=False):
    order_id: str

def stamp(state: Job, config: RunnableConfig) -> dict:
    mine = [k for k in config["configurable"] if k[:2] != "__"]
    print("configurable:", *sorted(mine))
    print("tags:", config.get("tags"), "| recursion_limit:",
          config.get("recursion_limit"), "| ticket:",
          config["metadata"].get("ticket"))
    print("the same as get_config():", get_config() is config)
    return {}

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    StateGraph(Job, config_schema=Job)          # the old way
print(fill(str(caught[0].message), 66))

graph = (StateGraph(Job).add_node(stamp).add_edge(START, "stamp")
         .compile(checkpointer=InMemorySaver()))
graph.invoke({"order_id": "LL-10423"},
             {"configurable": {"thread_id": "LL-10423"},
              "metadata": {"ticket": "T-10397"},
              "tags": ["refunds"], "recursion_limit": 25})
