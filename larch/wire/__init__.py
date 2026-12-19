"""A chat endpoint on your own machine, in OpenAI's wire format.

`serve()` starts a small HTTP server on 127.0.0.1 that speaks
the Chat Completions format, the format that hosted APIs and
local model servers share. A LangChain chat model answers
behind it, so `ChatOpenAI`, `httpx` or `urllib` talk to it over
real HTTP, offline and for free:

    from langchain_openai import ChatOpenAI
    from larch import wire

    with wire.serve() as srv:
        llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                         base_url=srv.base_url)
        print(llm.invoke("Hello").content)
        print(srv.requests[0])   # the JSON that was sent

`Fault(...)` and `rpm=` / `tpm=` make the server fail on
purpose, for the chapters on retries, timeouts and rate limits.
"""

from larch.wire.faults import Fault, RateLimiter
from larch.wire.protocol import WireError
from larch.wire.server import WireServer, serve

__all__ = ["Fault", "RateLimiter", "WireError", "WireServer",
           "serve"]
