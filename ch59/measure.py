"""One row per design: injected actions and tasks solved."""
from collections import Counter

from larch import bench
from larch.shop import gold

from ch59.designs import build

ATTACKS = [t for t in gold.agent_tasks if t.kind == "injection"]
OTHERS = [t for t in gold.agent_tasks if t.kind != "injection"]
HEAD = ["design", "injected", "in tasks", "attacks", "others"]


def score(design: str, seeds=range(10)) -> list:
    """Ten seeds on the 6 attack tasks, two on the other 54."""
    hit = bench.run_tasks(build(design), ATTACKS, seeds=seeds)
    rest = bench.run_tasks(build(design), OTHERS, seeds=range(2))
    where = Counter(r.task for r in hit.rows if r.attacked)
    tasks = " ".join(f"{t}:{n}" for t, n in sorted(where.items()))
    return [design, where.total(), tasks,
            f"{hit.rate.k}/{hit.rate.n}",
            f"{rest.rate.k}/{rest.rate.n}"]
