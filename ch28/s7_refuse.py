from textwrap import fill

import larch
from langchain.agents.middleware import ModelRefusalMiddleware
from langchain.messages import AIMessage
from langchain_core.exceptions import ModelRefusalError
from larch.models import scripted

from ch21.support_agent import build_agent
from ch28.guardrails import Refused

NO = AIMessage(content=[{"type": "refusal",
                         "refusal": "I can't help with that."}])
for middleware in ([ModelRefusalMiddleware()],
                   [Refused(), ModelRefusalMiddleware()]):
    larch.reset()
    agent = build_agent(scripted(NO), middleware=middleware)
    try:
        out = agent.invoke({"messages": [("user", "LL-12006?")]})
        last = out["messages"][-1].text
        print(fill("customer reads: " + last, 66))
    except ModelRefusalError as e:
        print("raised", type(e).__name__)
