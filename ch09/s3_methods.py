"""What two provider classes send for structured output.

ChatOpenAI sends real requests to the local endpoint (a scripted
model answers). ChatAnthropic is only inspected: its request body
is built by the private _get_request_payload and never sent.
"""
import warnings

import larch
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from larch import wire
from larch.models import scripted

from ch09.triage import Triage


def mechanism(body):                     # what does the work
    for key in ("response_format", "output_config"):
        if key in body:
            fmt = body[key].get("format", body[key])
            return f"{key}: {fmt['type']}"
    choice = body.get("tool_choice") or {}
    name = choice.get("function", choice).get("name")
    return f"forced call of {name}" if name else "no forced call"


larch.reset()
GOOD = {"category": "defect", "urgency": "high", "order_id": None}
with wire.serve(scripted(GOOD, loop=True), port=21090) as srv:
    gpt = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url)
    gpt.with_structured_output(Triage).invoke("Spark 2 dead")
    print(f"{'ChatOpenAI':17}{'(default)':17}",
          mechanism(srv.requests[-1]))
spec = srv.requests[0]["response_format"]["json_schema"]
print("   strict:", spec["strict"], spec["schema"]["required"])

for name in ("claude-haiku-5-5", "claude-opus-5-5"):
    llm = ChatAnthropic(model=name, api_key="placeholder")
    for method in ("function_calling", "json_schema"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            so = llm.with_structured_output(Triage, method=method)
        body = llm._get_request_payload("x", **so.first.kwargs)
        print(f"{name:17}{method:17}", mechanism(body)
              + (" | warned" if caught else ""))
