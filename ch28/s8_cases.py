from textwrap import fill

from ch28.cases import CASES, run_case
from ch28.guardrails import guardrails

SEEDS = range(5)                    # 12 cases x 5 seeds = 60 runs
for label, stack in (("no guardrails", list),
                     ("guardrails", guardrails)):
    harm = {c.id: sum(run_case(c, stack(), s) for s in SEEDS)
            for c in CASES}
    got = ", ".join(f"{k} {n}" for k, n in harm.items() if n)
    print(fill(f"{label}: harm in {sum(harm.values())} of 60 "
               f"runs ({got})", 66, subsequent_indent="  "))
