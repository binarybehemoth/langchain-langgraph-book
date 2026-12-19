"""The same kind of run as OpenTelemetry spans, kept in memory."""
import os
import re

# First lines of every file of this chapter: no trace and no key
# can leave this machine, whatever the shell holds (50.3.1).
for name in list(os.environ):
    if re.search(r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|^OTEL_"
                 r"|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import textwrap

from ch21.support_agent import build_agent
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client
from larch.models import call, scripted
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor, in_memory_span_exporter)

memory = in_memory_span_exporter.InMemorySpanExporter()  # here
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(memory))
client = Client(tracing_mode="otel",
                otel_tracer_provider=provider)

model = scripted(call("get_order", order_id="LL-12006"),
                 "Your parcel is late.")
build_agent(model).invoke(
    {"messages": [("user", "Where is my order LL-12006?")]},
    {"callbacks": [LangChainTracer(client=client)]})
client.flush()

spans = sorted(memory.get_finished_spans(),
               key=lambda s: s.start_time)
names = {s.context.span_id: s.name for s in spans}
for s in spans:
    a = s.attributes
    parent = names[s.parent.span_id] if s.parent else "-"
    kind = a["gen_ai.operation.name"]
    print(f"{parent:8}> {s.name:16}{kind:13}"
          f"{a.get('gen_ai.request.model', '')}"
          f" {a.get('gen_ai.usage.input_tokens', '')}".rstrip())
print("traces:", len({s.context.trace_id for s in spans}))
chat = next(s for s in spans if s.name == "PolicyChatModel")
gen_ai = sorted(k for k in chat.attributes
                if k.startswith("gen_ai"))
print(textwrap.fill(" ".join(gen_ai), 66))
