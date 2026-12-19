"""Usage, finish reasons and ids of a full reply and a cut one."""
import larch
from langchain_openai import ChatOpenAI
from larch import wire

larch.reset()
with wire.serve(port=21070) as srv:          # the local endpoint
    llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url)
    q = "Where is my order LL-12006?"
    replies = [llm.invoke(q), llm.invoke(q, max_tokens=5)]
for m in replies:
    meta, usage = m.response_metadata, m.usage_metadata
    print(repr(m.text[:32]), list(usage.values())[:2])
    fr = (meta["finish_reason"], meta["normalized_finish_reason"])
    print("  ", *fr, meta["id"], m.id[:8] + "...")
