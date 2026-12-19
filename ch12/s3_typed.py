"""Four modes in one loop, told apart by the type of a part."""
from langgraph.types import StreamPart

from ch12.s3_agent import ASK, build_agent


def handle(part: StreamPart, pending: list) -> str | None:
    match part["type"]:
        case "updates":
            return f"{', '.join(part['data'])} finished"
        case "messages":
            msg, meta = part["data"]
            pending.append(msg)
            if msg.type == "tool" or msg.chunk_position == "last":
                n, pending[:] = len(pending), []
                return f"{n} from {meta['langgraph_node']}"
        case "custom":
            return str(part["data"])
        case "tools":
            e = part["data"]
            more = e.get("tool_name") or e.get("delta") or \
                type(e.get("output")).__name__
            return f"{e['event']} {more}"


pending: list = []                  # chunks of the current reply
modes = ["updates", "messages", "custom", "tools"]
for part in build_agent().stream(ASK, stream_mode=modes,
                                 version="v2"):
    if line := handle(part, pending):
        print(f"{part['type']:8} | {line}")
