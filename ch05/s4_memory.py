"""Memory: the graph of s4_graph.py with a checkpointer."""
import textwrap

import larch
from langgraph.checkpoint.memory import InMemorySaver

from ch05.s1_task import QUESTION
from ch05.s4_graph import builder

larch.reset()
graph = builder.compile(checkpointer=InMemorySaver())
sofia = {"configurable": {"thread_id": "sofia-1"}}
other = {"configurable": {"thread_id": "t-2"}}
later = "Which order did I ask about?"
for config, text in [(sofia, QUESTION), (sofia, later),
                     (other, later)]:
    out = graph.invoke({"messages": [("user", text)]}, config)
    print(config["configurable"]["thread_id"], "|",
          len(out["messages"]), "messages |",
          textwrap.shorten(out["messages"][-1].text, 42))
try:
    graph.invoke({"messages": [("user", QUESTION)]})  # no thread
except ValueError as e:
    print(textwrap.fill(f"{type(e).__name__}: {e}", 66))
