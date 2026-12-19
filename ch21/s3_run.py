"""One run of the support agent (S2), and what invoke returns."""
import larch
from larch.cost import cost

from ch21.support_agent import build_agent

larch.reset()
out = build_agent().invoke({"messages": [(
    "user", "The stove in my order LL-10423 arrived broken. "
            "Refund please. maya.ortiz@fernmail.example")]})

print("keys:", list(out))
print("types:", [m.type for m in out["messages"]])
replies = [m for m in out["messages"] if m.type == "ai"]
for m in replies:
    u = m.usage_metadata
    print(f"  {m.name}: {u['input_tokens']:,} in,",
          f"{u['output_tokens']} out ->",
          [c["name"] for c in m.tool_calls] or "answer")
usd = sum(cost(m, "larch-sim-1") for m in replies)
print(f"bill: USD {usd:.4f}")
print("answer:", out["messages"][-1].text[:44], "...")
