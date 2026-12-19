"""The support agent's baseline on the 60 gold support tasks."""
from larch import bench
from larch.models import get_model

from ch21.support_agent import build_agent


def build(shop, seed):              # a fresh agent for every task
    return build_agent(get_model(seed=seed), shop=shop)


report = bench.run_tasks(build, seeds=(0, 1, 2))   # 180 runs
print(report.table())
print("complete answers:", report.rate_of("answer_ok"))
print("failed with seed 0:")
for row in report.failures():
    if row.seed == 0:
        calls = ", ".join(name for name, _ in row.calls)
        print(f"  {row.task} {row.intent:15} {calls or '(none)'}")
