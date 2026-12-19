"""A declared and a compiled subagent behind the task tool."""
from deepagents import CompiledSubAgent, create_deep_agent

import larch
from larch import tokens
from larch.cost import Budget
from larch.models import call, get_model, scripted
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent

def task(kind, text):
    return call("task", subagent_type=kind, description=text)

ASK = ("Refund the broken stove on LL-10423 for "
       "maya.ortiz@fernmail.example.")
LINE = "LL-10423 refunded 54.0 to /returns/p1.md"

larch.reset()
inside = Budget()                        # the money desk's calls
money = build_agent(get_model(callbacks=[inside]), name="money",
                    tools=make_tools(names=("get_order",
                                            "refund_order")))
clerk = scripted(call("write_file", file_path="/returns/p1.md",
                      content=LINE[:24]), "Written.")
subagents = [
    {"name": "clerk", "description": "Writes report lines.",
     "system_prompt": "Write the line to the file named.",
     "tools": [], "model": clerk},
    CompiledSubAgent(name="money", runnable=money,
                     description="Refunds and returns.")]
main = scripted([task("money", ASK), task("billing", "Bill it.")],
                task("clerk", LINE), "Done.")
out = create_deep_agent(main, subagents=subagents).invoke(
    {"messages": [("user", "Settle Maya's stove.")]})
for m in out["messages"]:
    if m.type == "tool":
        n = tokens.count(m.text)
        print(f"back {n:3} tokens: {m.text[:47]}")
print(f"down {tokens.count(ASK)} tokens; inside money:",
      f"{inside.calls} calls, {inside.input_tokens:,} tokens")
sent = clerk.last_turn
print("clerk got:", *(m.type for m in sent.messages[:2]), "|",
      *sent.tool_names[:4], "...")
print("files:", list(out["files"]))
