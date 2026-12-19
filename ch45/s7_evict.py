"""A large tool result goes to a file; grep finds the lines."""
from deepagents import FilesystemMiddleware, create_deep_agent
from langchain.tools import tool

import larch
from larch import shop, tokens
from larch.models import call, scripted

@tool
def open_tickets() -> str:
    """All 400 tickets, one per line: id, order id, subject."""
    rows = shop.default().query(
        "SELECT ticket_id, order_id, subject FROM tickets")
    return "\n".join(" ".join(map(str, r.values())) for r in rows)

larch.reset()
model = scripted(call("open_tickets"),
                 call("grep", pattern="stove",
                      output_mode="content",
                      path="/large_tool_results/"),
                 "Six tickets.")
files = FilesystemMiddleware(tool_token_limit_before_evict=1_000)
out = create_deep_agent(model, [open_tickets], middleware=[files]
                        ).invoke({"messages": [("user", "Which "
                                 "tickets are about stoves?")]})
result, found = out["messages"][2], out["messages"][4]
full = tokens.count(open_tickets.invoke({}))
print(f"{full:,} tokens ->", tokens.count(result.text),
      "in the message:", result.text[:30])
print(*result.text.splitlines()[-4:-1], sep="\n")
lines = found.text.splitlines()
print(f"grep: {len(lines) - 1} lines, from",
      lines[1].strip()[:44])
