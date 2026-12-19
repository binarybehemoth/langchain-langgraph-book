"""Which agent is working: status lines from the nested stream."""
from collections import Counter

import larch

from ch43.team import ASK, build


def doing(chunk):                        # what this part is about
    if chunk.type == "tool":
        return f"result of {chunk.name}"
    calls = getattr(chunk, "tool_call_chunks", None)
    if calls:                        # the first piece is named
        return calls[0]["name"] and f"calls {calls[0]['name']}"
    return chunk.content and "writes"

ask = {"messages": [("user", ASK["S1"])]}
for nested in (True, False):
    larch.reset()
    parts, last = Counter(), None
    for part in build().stream(ask, stream_mode="messages",
                               subgraphs=nested, version="v2"):
        chunk, meta = part["data"]
        agent = meta["lc_agent_name"]
        parts[agent] += 1
        now = (len(part["ns"]), agent, doing(chunk))
        if nested and now[2] and now != last:
            print("  " * now[0] + f"[{agent}] {now[2]}")
            last = now
    print(f"subgraphs={nested}: parts by agent {dict(parts)}")
