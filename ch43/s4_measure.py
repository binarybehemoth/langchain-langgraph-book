"""One agent, a supervisor with tools, a supervisor graph."""
from larch import bench
from larch.models import get_model

from ch21.support_agent import build_agent
from ch43 import supervisor_graph, team


def single(shop, seed):                # the baseline of 21.7
    return build_agent(get_model(seed=seed), shop=shop)

for name, build in (("single", single), ("tools", team.build),
                    ("graph", supervisor_graph.build)):
    r = bench.run_tasks(build, seeds=(0, 1, 2))     # 180 runs
    print(f"{name}: solved {r.rate}")
    print(f"  complete answers {r.rate_of('answer_ok')}")
    print(f"  per task {r.mean('model_calls'):.1f} model calls, "
          f"{r.mean('tokens_in'):,.0f} tokens in, "
          f"{r.mean('tokens_out'):.0f} out, "
          f"{r.mean('seconds'):.1f} s")
    passed = [row.passed for row in r.rows]
    if name == "tools":
        tools_passed = passed
    if name == "graph":
        same = sum(a == b for a, b in zip(passed, tools_passed))
        print(f"  same verdict as tools in {same} of "
              f"{len(passed)}")
