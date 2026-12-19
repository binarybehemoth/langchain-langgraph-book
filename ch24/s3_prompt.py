"""The situational prompt: its size, then the agent with it."""
from larch import bench, tokens
from larch.models import get_model

from ch21.support_agent import build_agent
from ch24.prompt import RULES, prompt_for, situation

for said in ("Hello!", "Where is my parcel LL-12006? It is late.",
             "My stove arrived broken. Refund please."):
    print(f"{tokens.count(prompt_for(said)):4} tokens: {said}")
report = bench.run_tasks(lambda shop, seed: build_agent(
    get_model(seed=seed), shop=shop, system_prompt=RULES,
    middleware=[situation]), seeds=(0, 1, 2))      # 180 runs
print("solved:", report.rate)
print("complete answers:", report.rate_of("answer_ok"))
print(f"input tokens per task: {report.mean('tokens_in'):,.0f}")
