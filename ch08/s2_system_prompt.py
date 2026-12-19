"""A system prompt in five named parts, and one rule measured."""
from langchain.agents import create_agent
from larch import bench, tokens
from larch.models import get_model
from larch.shop.tools import SUPPORT

PARTS = {
    "role": "You are the shop assistant of Larch & Lantern.",
    "rules": "Never refund more than USD 100. Open a ticket when "
             "a refund needs approval.",
    "tools": "Use get_order for orders and track_shipment for "
             "parcels.",
    "examples": 'Customer: "Where is LL-12006?" You: call '
                "track_shipment.",
    "output": "Answer in at most 3 sentences. Cite handbook ids.",
}
RULE = ("Ask for the order id and email before discussing "
        "an order.")                    # the rule under test


def system_prompt(*extra_rules: str) -> str:
    """Join the parts under headings; extra rules go to RULES."""
    parts = dict(PARTS)
    parts["rules"] = " ".join([PARTS["rules"], *extra_rules])
    return "\n\n".join(f"## {name.upper()}\n{text}"
                       for name, text in parts.items())


print(*(f"{n} {tokens.count(t)}" for n, t in PARTS.items()),
      "| prompt", tokens.count(system_prompt()))   # tokens


for label, prompt in [("without the rule", system_prompt()),
                      ("with the rule", system_prompt(RULE))]:
    def build(shop, seed):              # a fresh agent per run
        model = get_model(seed=seed)   # errs at set rates
        return create_agent(model, SUPPORT, system_prompt=prompt)
    report = bench.run_tasks(build, seeds=(0, 1))   # 60 x 2
    t52 = next(r for r in report.rows
               if r.task == "t52" and r.seed == 0)
    print(label)
    print("  final checks pass", report.rate_of("state_ok"))
    print("  expected calls   ", report.rate_of("calls_ok"))
    print("  t52 calls:", ", ".join(n for n, _ in t52.calls))
