"""A handler that tallies a run's events, and a custom event."""
from collections import Counter

from langchain_core.callbacks import (BaseCallbackHandler,
                                      dispatch_custom_event)
from langchain_core.runnables import RunnableLambda

from ch12.s3_agent import ASK, build_agent


class Tally(BaseCallbackHandler):
    def __init__(self) -> None:
        self.seen: Counter = Counter()

    def on_chat_model_start(self, serialized, messages, **kw):
        self.seen["model"] += 1

    def on_llm_new_token(self, token, **kw):
        self.seen["token"] += 1

    def on_custom_event(self, name, data, **kw):
        self.seen[name] += data["n"]


tally = Tally()
config = {"callbacks": [tally]}
build_agent().invoke(ASK, config)
print("invoke:  ", dict(tally.seen))
list(build_agent().stream(ASK, config, stream_mode="messages",
                          version="v2"))
print("+ stream:", dict(tally.seen))
scans = RunnableLambda(lambda order_id: dispatch_custom_event(
    "scans read", {"n": 4, "order_id": order_id}))
scans.invoke("LL-12006", config)
print("+ custom:", dict(tally.seen))
try:
    dispatch_custom_event("scans read", {"n": 4})  # no run
except RuntimeError as e:
    print(str(e).split(".")[0])
