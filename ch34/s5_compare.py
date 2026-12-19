"""The graph by hand against create_agent: the same 180 runs."""
from larch import bench
from larch.models import get_model

from ch21.support_agent import build_agent
from ch34.agent_graph import build

def compare(agents: dict, field: str = "passed") -> list:
    """Run each agent on 60 tasks x 3 seeds; return the pairs."""
    runs = []
    for name, make in agents.items():
        r = bench.run_tasks(lambda shop, seed: make(
            get_model(seed=seed), shop=shop), seeds=(0, 1, 2))
        print(f"{name:12} {field} {r.rate_of(field)}")
        print(f"  complete answers {r.rate_of('answer_ok').k}, "
              f"{r.mean('model_calls'):.2f} model calls, "
              f"{r.mean('tokens_in'):,.0f} tokens in")
        runs.append(r.rows)
    return list(zip(*runs))

if __name__ == "__main__":
    pairs = compare({"by hand": build,
                     "create_agent": build_agent})
    for key in ("passed", "calls", "tokens_in", "answer"):
        same = sum(getattr(a, key) == getattr(b, key)
                   for a, b in pairs)
        print(f"same {key:9}: {same} of {len(pairs)} runs")
