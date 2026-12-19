"""TokenBudget tested at three levels: hook, agent, gold tasks."""
import larch
from langgraph.checkpoint.memory import InMemorySaver
from larch import bench
from larch.models import get_model, scripted

from ch21.support_agent import build_agent
from ch22.middleware import TokenBudget

# 1. The hook as a function: a state by hand, no model, no graph.
hook = TokenBudget(100).before_model
assert hook({"tokens_used": 100}, None)["jump_to"] == "end"
assert hook({"tokens_used": 99}, None) is None

# 2. An agent with the scripted model: one budget per thread.
larch.reset()
model = scripted("Hello Maya, how can I help?", "never sent")
agent = build_agent(model, middleware=[TokenBudget(2_000)],
                    checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "maya-1"}}
for text in ("Hi", "Are you still there?"):
    out = agent.invoke({"messages": [("user", text)]}, cfg)
assert model.calls == 1 and out["tokens_used"] >= 2_000
print("levels 1 and 2 passed; model calls:", model.calls)

# 3. The 60 gold tasks, simulated assistant, seeds 0, 1 and 2.
for mw in ([], [TokenBudget(6_000)]):
    r = bench.run_tasks(lambda shop, seed: build_agent(
        get_model(seed=seed), shop=shop, middleware=mw),
        seeds=(0, 1, 2))                       # 180 runs
    print("budget 6,000" if mw else "no budget", "| tokens in:",
          f"{r.mean('tokens_in'):,.0f}")
    print("  solved:  ", r.rate)
    print("  complete:", r.rate_of("answer_ok"))
