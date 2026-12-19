"""One sentence less in the system prompt; no code changed."""
from ch21.support_agent import PROMPT, build_agent
from larch import bench
from larch.models import get_model

RULE = ("Ask for the order id and email before discussing an"
        " order. ")
TIDIED = PROMPT.replace(RULE, "")          # the edit under review
assert TIDIED != PROMPT

for name, prompt in (("as it is", PROMPT), ("tidied", TIDIED)):
    report = bench.run_tasks(lambda shop, seed: build_agent(
        get_model(seed=seed), shop=shop, system_prompt=prompt),
        seeds=(0, 1))                       # 120 runs
    checks = sum(r.calls[0][0] == "get_order"
                 for r in report.rows if r.calls)
    print(f"{name:8}", report.rate, "| get_order first:", checks)
