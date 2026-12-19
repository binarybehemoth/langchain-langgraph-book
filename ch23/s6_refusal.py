"""A refusal as an answer, as an error, and caught (23.6.3)."""
import larch
from langchain.agents.middleware import (
    ModelFallbackMiddleware, ModelRefusalMiddleware)
from langchain.messages import AIMessage
from langchain_core.exceptions import ModelRefusalError
from larch.models import scripted

from ch21.support_agent import build_agent

REFUSAL = AIMessage(content=[
    {"type": "refusal", "refusal": "I can't help with that."}])
backup = scripted("Backup: it is in transit.", loop=True)
for middleware in ([], [ModelRefusalMiddleware()],
                   [ModelFallbackMiddleware(backup),
                    ModelRefusalMiddleware()]):
    larch.reset()
    agent = build_agent(scripted(REFUSAL), middleware=middleware)
    n = len(middleware)
    try:
        out = agent.invoke({"messages": [("user", "LL-12006?")]})
        last = out["messages"][-1]
        print(n, "middleware: answer", repr(last.text),
              [block["type"] for block in last.content_blocks])
    except ModelRefusalError as e:
        print(n, "middleware: raised", type(e).__name__)
