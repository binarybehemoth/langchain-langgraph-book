from larch import bench
from larch.models import get_model

from ch21.support_agent import build_agent
from ch28.guardrails import SoftBudget


def build(shop, seed):                # 22.8's measurement, again
    return build_agent(get_model(seed=seed), shop=shop,
                       middleware=[SoftBudget(6_000)])


report = bench.run_tasks(build, seeds=(0, 1, 2))      # 180 runs
print("tokens in:", f"{report.mean('tokens_in'):,.0f}")
print("solved:   ", report.rate)
print("complete: ", report.rate_of("answer_ok"))
print("refused calls:", sum(r.blocked for r in report.rows))
