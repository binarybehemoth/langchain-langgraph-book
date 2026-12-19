"""The support agent with more and more tools (180 runs each)."""
from larch import bench, tokens
from larch.models import get_model
from larch.shop.tools import many

from ch21.support_agent import build_agent

for n in (12, 24, 40):                  # 12 = the support tools
    report = bench.run_tasks(lambda shop, seed: build_agent(
        get_model(seed=seed), shop=shop, tools=many(n, shop)),
        seeds=(0, 1, 2))
    print(f"{n} tools: schemas {tokens.count_tools(many(n)):,} "
          f"tokens, {report.mean('tokens_in'):,.0f} in per task")
    print(f"  solved {report.rate}")
