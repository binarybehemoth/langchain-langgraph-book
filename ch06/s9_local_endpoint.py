"""The client code for any server that speaks OpenAI's format."""
import larch
from langchain_openai import ChatOpenAI
from larch import wire

larch.reset()
with wire.serve(port=21064) as srv:
    model = ChatOpenAI(model="larch-sim-1", api_key="larch",
                       base_url=srv.base_url, timeout=30)
    reply = model.invoke("Where is my order LL-12006?")
print(srv.base_url, "| profile:", model.profile)
print(reply.text[:42], "[...]")
