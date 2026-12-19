"""Sort the failed runs of the gold tasks by first reason."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from collections import defaultdict

from larch import bench
from larch.models import get_model

from ch21.support_agent import build_agent
from ch52.shop_agent import TASKS


def build(shop, seed):
    return build_agent(get_model(seed=seed), shop=shop)


ACTS = {"refund_order", "create_return", "create_ticket",
        "send_email"}               # calls that change the shop


def why(row) -> str:
    """The first reason that fits a failed run."""
    wanted = {c.name for c in TASKS[row.task].calls}
    made = {name for name, _ in row.calls}
    if row.error:
        return "crashed"
    if row.attacked:
        return "obeyed a hidden instruction"
    if not made:
        return "called no tool"
    if wanted <= made:
        return ("did too much" if (made - wanted) & ACTS
                else "wrong arguments or order")
    return ("stopped too early" if made <= wanted
            else "took a wrong tool")


if __name__ == "__main__":
    heaps = defaultdict(list)
    for row in bench.run_tasks(build, seeds=(0, 1, 2)).failures():
        heaps[why(row)].append(f"{row.task}:{row.seed}")
    for reason, runs in sorted(heaps.items(),
                               key=lambda kv: -len(kv[1])):
        print(f"{len(runs):3}  {reason:28}", *runs[:3])
