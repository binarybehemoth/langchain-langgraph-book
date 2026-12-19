import larch
from langchain.agents import create_agent
from larch.models import get_model
from larch.shop import gold

from ch18.rag import SYSTEM, search_tool

larch.reset()
agent = create_agent(get_model(), [search_tool()],
                     system_prompt=SYSTEM)       # steady model
q29 = gold.questions[28].question
tokens = 0                            # text tokens of the answer
for part in agent.stream({"messages": [("human", q29)]},
                         stream_mode=["updates", "messages"],
                         version="v2"):
    data = part["data"]
    if part["type"] == "messages":      # (chunk, metadata)
        tokens += data[0].type == "AIMessageChunk" \
            and bool(data[0].text)
        continue
    for node, update in data.items():   # one update per node
        docs = [d for m in update["messages"] if m.type == "tool"
                for d in m.artifact]
        print(f"after {tokens:2d} tokens, {node} update:",
              sorted({d.metadata["doc_id"] for d in docs}))
print(tokens, "tokens of the answer in all")
