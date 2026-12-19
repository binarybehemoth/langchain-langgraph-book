"""One run per stream mode: how many parts, how many bytes."""
import json
from typing import get_args

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import StreamMode
from larch import clock

from ch38.s1_agent import ASK, agent

def plain(o):                       # what json cannot serialize
    return o.model_dump() if hasattr(o, "model_dump") else str(o)

def size(part) -> int:              # bytes, sent as JSON
    return len(json.dumps(part, default=plain))

class Stamps(BaseCallbackHandler):        # in the model's thread
    def __init__(self):
        self.times = []                   # virtual time per token

    def on_llm_new_token(self, token, **kwargs):
        self.times += [clock.elapsed()] if token else []


print("mode        parts   bytes  first token  end")
for mode in get_args(StreamMode):         # the eight modes
    graph, stamps = agent(checkpointer=InMemorySaver()), Stamps()
    config = {"configurable": {"thread_id": "s1"},
              "callbacks": [stamps]}
    parts = list(graph.stream(ASK, config, stream_mode=mode,
                              version="v2"))
    first = f"{stamps.times[0]:.2f} s" if stamps.times else "-"
    print(f"{mode:12}{len(parts):3}{sum(map(size, parts)):9,}"
          f"{first:>12}{clock.elapsed():6.2f} s")
