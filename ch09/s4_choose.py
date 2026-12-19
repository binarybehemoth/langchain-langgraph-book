"""Which request an agent sends to two Claude models (9.4.3).

A mock transport keeps each request body and raises before
anything is sent: no key is needed and no answer is invented.
"""
import json

import httpx2
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_anthropic import ChatAnthropic

from ch09.triage import Triage

sent = []


def capture(request):               # keep the body, send nothing
    sent.append(json.loads(request.content))
    raise httpx2.ConnectError("not sent", request=request)


def claude(name):
    client = httpx2.Client(
        transport=httpx2.MockTransport(capture))
    return ChatAnthropic(model=name, api_key="placeholder",
                         max_retries=0, http_client=client)


FORMATS = (("bare schema", Triage),
           ("ToolStrategy", ToolStrategy(Triage)))
for name in ("claude-haiku-5-5", "claude-opus-5-5"):
    llm = claude(name)
    print(name, "| profile structured_output:",
          llm.profile["structured_output"])
    for label, fmt in FORMATS:
        agent = create_agent(llm, [], response_format=fmt)
        try:
            agent.invoke({"messages": [("user", "Spark 2 dead")]})
        except Exception as e:          # the transport's refusal
            error = type(e).__name__
        body = sent[-1]
        via = (f"output_config {list(body['output_config'])}"
               if "output_config" in body else
               f"tool_choice {body.get('tool_choice')}")
        print(f"   {label:13}->", via)
print("raised:", error)
