"""Cutting Maya's conversation: a slice, then trim_messages."""
import textwrap

import larch
from langchain.messages import HumanMessage, trim_messages
from langchain_core.exceptions import ModelInvalidRequestError
from langchain_openai import ChatOpenAI
from larch import wire

from ch07.s6_history import ids, maya_history

larch.reset()
history = maya_history()          # 17 messages, 296 tokens
question = HumanMessage("And my order LL-11873?", id="h5")
cut = history[-6:]                    # what the chat window did
print("history[-6:]: ", ids(cut))
with wire.serve(port=21071) as srv:
    llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url, max_retries=0)
    try:
        llm.invoke(cut + [question])
    except ModelInvalidRequestError as e:
        print(type(e).__name__)
        print(textwrap.fill(str(e), 66))
    turns = {"include_system": True, "start_on": "human"}
    for extra in ({}, turns):
        kept = trim_messages(history, max_tokens=120,
                             token_counter="approximate", **extra)
        print("trim_messages:", ids(kept))
    llm.invoke(kept + [question])
    print(srv.log)
