"""An off-by-one that the sixty gold tasks cannot see."""
from ch21.support_agent import build_agent
from larch import bench
from larch.models import get_model
from larch.shop import gold

from ch49.cap import RefundCap

asked = {c.args["amount"] for t in gold.agent_tasks
         for c in t.calls if c.name == "refund_order"}
print("refunds in the gold tasks:", sorted(asked))


class OffByOne(RefundCap):         # the bug: >= instead of >
    def refuses(self, amount: float) -> bool:
        return amount >= self.limit


for cap in (RefundCap(), OffByOne()):
    report = bench.run_tasks(lambda shop, seed: build_agent(
        get_model(seed=seed), shop=shop, middleware=[cap]),
        seeds=(0, 1))                       # 120 runs
    print(f"{type(cap).__name__:9}", report.rate)
    print(f"{'':9} refuses USD 100.00: {cap.refuses(100.00)}")
