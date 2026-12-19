"""Tool-call accuracy with good, vague and forty tools (seeded)."""
from langchain.agents import create_agent
from larch import bench
from larch.models import get_model
from larch.shop import tools
from larch.sim import SUPPORT_PROMPT

SETS = {"12 support tools": lambda s: tools.make_tools(
            s, names=tools.SUPPORT_NAMES),
        "vague descriptions": tools.bad_descriptions,
        "40 tools": lambda s: tools.many(40, s)}


def short(rate: bench.Rate) -> str:
    low, high = rate.interval
    return f"{rate.k:2}/{rate.n} {low:4.0%}-{high:.0%}"


print(f"{'tool set':19}{'checks pass':16}{'expected calls':16}"
      "wrong tool")
for name, make in SETS.items():
    def build(shop, seed, make=make):
        model = get_model(seed=seed)    # errs at set rates
        return create_agent(model, make(shop),
                            system_prompt=SUPPORT_PROMPT)
    report = bench.run_tasks(build, seeds=(0,))     # 60 runs
    wrong = sum(any(n not in tools.SUPPORT_NAMES
                    for n, _ in r.calls) for r in report.rows)
    print(f"{name:19}{short(report.rate_of('state_ok')):16}"
          f"{short(report.rate_of('calls_ok')):16}"
          f"{short(bench.Rate(wrong, len(report.rows)))}")
