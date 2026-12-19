"""Tool selection on forty tools: recall first, then the agent."""
from larch import bench
from larch.models import get_model
from larch.shop import gold
from larch.shop.tools import many

from ch21.support_agent import build_agent
from ch24.tools import TopTools

ACTIONS = ["get_order", "refund_order", "create_ticket",
           "create_return"]
SIX = ACTIONS + ["search_handbook", "search_products"]


def recall(selector: TopTools) -> int:
    """Gold tasks whose tools are all among the tools offered."""
    found = 0
    for task in gold.agent_tasks:
        offered = selector.select(task.messages, many(40))
        found += {c.name for c in task.calls} <= {
            t.name for t in offered}
    return found


print("recall of best 8 + actions:", recall(TopTools(8, ACTIONS)))
print("recall of best 8 + six:    ", recall(TopTools(8, SIX)))
for name, chosen in (("all 40", []), ("best 8 + six", [
        TopTools(8, SIX)])):
    report = bench.run_tasks(lambda shop, seed: build_agent(
        get_model(seed=seed), shop=shop, tools=many(40, shop),
        middleware=chosen), seeds=(0, 1, 2))      # 180 runs each
    print(f"{name:13}{report.rate}, "
          f"{report.mean('tokens_in'):,.0f} in")
