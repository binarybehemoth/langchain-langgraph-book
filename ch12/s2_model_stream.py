"""A model's stream over HTTP, with and without usage."""
import larch
from langchain_openai import ChatOpenAI
from larch import wire
from larch.models import scripted

larch.reset()
brain = scripted("It is late, held in Salt Lake City.", loop=True)
ask = "Where is my order LL-12006?"
with wire.serve(brain, port=21120) as srv:
    for usage in (False, True):
        llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                         base_url=srv.base_url,
                         stream_usage=usage)
        chunks = list(llm.stream(ask))
        print(f"stream_usage={usage}: {len(chunks)} chunks,",
              "sent:", srv.requests[-1].get("stream_options"))
        print("  ", "|".join(c.text for c in chunks))
        for i, c in enumerate(chunks):
            if u := c.usage_metadata:
                print(f"   #{i} usage: in {u['input_tokens']},"
                      f" out {u['output_tokens']}")
            if c.chunk_position:
                print(f"   #{i} {c.chunk_position=}")
