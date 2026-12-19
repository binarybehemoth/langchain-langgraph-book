"""Messages: tokens as the model writes them, and tool results."""
from ch12.s3_agent import ASK, build_agent

steps: dict[str, list[str]] = {}
for part in build_agent().stream(ASK, stream_mode="messages",
                                 version="v2"):
    msg, meta = part["data"]
    step = f"{meta['langgraph_step']} {meta['langgraph_node']}"
    calls = getattr(msg, "tool_call_chunks", [])  # call pieces
    piece = msg.text or "".join(c["args"] for c in calls)
    steps.setdefault(step, []).append(
        piece or f"({msg.chunk_position})")
for step, pieces in steps.items():
    print(f"{step}:", "|".join(pieces))
