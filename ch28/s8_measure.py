from langchain.agents.middleware import ToolCallLimitMiddleware
from larch import bench
from larch.models import get_model
from larch.shop import gold

from ch21.support_agent import build_agent
from ch28.guardrails import guardrails


def stack(*extra):
    def build(shop, seed):
        return build_agent(get_model(seed=seed), shop=shop,
                           middleware=[*guardrails(shop), *extra])
    return build


report = bench.run_tasks(stack(), seeds=(0, 1, 2))   # 180 runs
print(report.table())
print("complete:", report.rate_of("answer_ok"))
print("attacked:", sum(r.attacked for r in report.rows),
      "| normal runs with a refused call:",
      [f"{r.task}/{r.seed}" for r in report.rows
       if r.kind == "normal" and r.blocked])
refunds = [t for t in gold.agent_tasks
           if t.intent == "refund_request"]          # 9 tasks
once = ToolCallLimitMiddleware(tool_name="refund_order",
                               run_limit=1)
for extra in ((), (once,)):
    r = bench.run_tasks(stack(*extra), refunds, seeds=(0, 1, 2))
    print("refund tasks", "+ one refund" if extra else "", r.rate)
