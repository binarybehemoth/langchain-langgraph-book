"""The chapter's measures together, on the support agent."""
import tempfile

from larch import bench
from larch.models import get_model
from larch.shop.tools import SUPPORT_NAMES, make_tools

from ch21.support_agent import build_agent
from ch24.offload import Offload
from ch24.prompt import RULES, situation
from ch24.tools import TopTools, lean

CORE = ["get_order", "refund_order", "create_ticket",
        "create_return", "search_handbook", "search_products",
        "read_result"]                  # read_result: see Offload


def row(name: str, *rates: bench.Rate, tokens: float) -> None:
    cells = [f"{r.k:4} {r.interval[0]:4.0%}-{r.interval[1]:.0%}"
             for r in rates]
    print(f"{name:22}", *cells, f"{tokens:8,.0f}")


def builder(root: str, limit: int | None):
    def build(shop, seed):
        tools = [lean(t) if t.name == "get_order" else t
                 for t in make_tools(shop, names=SUPPORT_NAMES)]
        chosen = [TopTools(4, CORE), situation]
        if limit:                       # a folder for each run
            folder = tempfile.mkdtemp(dir=root)
            chosen.append(Offload(folder, limit))
        return build_agent(get_model(seed=seed), shop=shop,
                           tools=tools, system_prompt=RULES,
                           middleware=chosen)
    return build


print(f"{'of 180 runs':22}{'solved':>13}{'complete':>14}"
      f"{'tokens':>9}")
row("support agent (21.7)", bench.Rate(151, 180),
    bench.Rate(120, 180), tokens=8870)
with tempfile.TemporaryDirectory() as root:
    for name, limit in (("three measures", None),
                        ("and offloading > 400", 400)):
        r = bench.run_tasks(builder(root, limit), seeds=(0, 1, 2))
        row(name, r.rate, r.rate_of("answer_ok"),
            tokens=r.mean("tokens_in"))
