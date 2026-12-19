"""Two providers' replies read through standard content blocks.

The reply bodies are written here by hand in the shape of each
provider's API reference; a mock transport hands them to the SDK, so
nothing leaves the machine and no key is needed.
"""
import httpx2
from langchain.messages import AIMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

OPENAI = {"id": "chatcmpl-01", "object": "chat.completion",
          "created": 1796115600, "model": "gpt-6-luna",
          "choices": [{"index": 0, "finish_reason": "stop",
                       "message": {"role": "assistant", "content": None,
                                   "refusal": "I can't share that."}}],
          "usage": {"prompt_tokens": 31, "completion_tokens": 6,
                    "total_tokens": 37}}


def replay(body):
    """An HTTP client that answers every request with body."""
    return httpx2.Client(transport=httpx2.MockTransport(
        lambda request: httpx2.Response(200, json=body)))


ANTHROPIC = {"type": "message", "role": "assistant", "id": "m1",
    "model": "claude-opus-5-5", "stop_reason": "tool_use",
    "usage": {"input_tokens": 420, "output_tokens": 61},
    "content": [
        {"type": "thinking", "signature": "EqQB",
         "thinking": "No scan for 8 days: the parcel is stuck."},
        {"type": "text", "text": "Let me ask the carrier."},
        {"type": "tool_use", "id": "toolu_01",
         "name": "track_shipment",
         "input": {"order_id": "LL-12006"}}]}
claude = ChatAnthropic(model="claude-opus-5-5",
    api_key="placeholder", http_client=replay(ANTHROPIC))
reply = claude.invoke("Where is my order LL-12006?")
try:
    print(reply.content.strip())     # code written for str
except AttributeError as e:
    print("AttributeError:", e)
for block in reply.content_blocks:
    print(f"{block['type']:10}", list(block)[1:])
print("text:", reply.text, "| tool_calls:", len(reply.tool_calls))
gpt = ChatOpenAI(model="gpt-6-luna", api_key="placeholder",
                 http_client=replay(OPENAI))
refused = gpt.invoke("What is Sofia Brandt's home address?")
print(refused.content_blocks, repr(refused.text))
bare = AIMessage(reply.content)         # provider name lost
print([b["type"] for b in bare.content_blocks])
