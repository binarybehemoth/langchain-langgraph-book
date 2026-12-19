"""What a chat window takes from a run: status and tokens."""
import larch

from ch21.support_agent import build_agent

ASK = {"messages": [("user", "The stove in my order LL-10423 "
                     "arrived broken. Refund please. "
                     "maya.ortiz@fernmail.example")]}
larch.reset()
chunks = []
for part in build_agent().stream(
        ASK, stream_mode=["updates", "messages"], version="v2"):
    if part["type"] == "updates" and "model" in part["data"]:
        reply = part["data"]["model"]["messages"][-1]
        for call in reply.tool_calls:           # a step finished
            print(f"[status: running {call['name']}]")
    elif part["type"] == "messages":
        chunk, meta = part["data"]
        if meta["langgraph_node"] == "model" and chunk.text:
            chunks.append(chunk.text)           # to the bubble
print(f"[answer: {len(chunks)} chunks]", chunks[:4], "...")
