"""Six trajectory matches against the gold calls, 180 runs."""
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

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from larch.models import get_model
from openevals.trajectory import create_trajectory_match_evaluator

from ch21.support_agent import build_agent
from ch52.shop_agent import TASKS, scorecard


def gold_messages(task) -> list:
    """The expected calls written as a conversation."""
    out = []
    for turn in task.messages[:-1]:     # earlier turns: asked
        out += [HumanMessage(turn), AIMessage("")]
    out.append(HumanMessage(task.messages[-1]))
    for i, c in enumerate(task.calls):
        call = {"name": c.name, "args": c.args, "id": f"g{i}"}
        out += [AIMessage("", tool_calls=[call]),
                ToolMessage("", tool_call_id=f"g{i}")]
    return out + [AIMessage(task.answer)]


RULES = {"refund_order": ["order_id", "amount"],    # these count
         "create_return": ["order_id", "sku"],
         "create_ticket": ["email"], "send_email": ["to"],
         "search_handbook": "ignore", "search_products": "ignore"}
FORMS = [("strict", "exact", None), ("strict", "ignore", None),
         ("unordered", "ignore", None),
         ("subset", "ignore", None), ("superset", "exact", None),
         ("superset", "exact", RULES)]

card = scorecard(lambda shop, seed: build_agent(
    get_model(seed=seed), shop=shop), repetitions=3)
good = sum(r.scores["solved"] for r in card.rows)
for mode, args, rules in FORMS:
    match = create_trajectory_match_evaluator(
        trajectory_match_mode=mode, tool_args_match_mode=args,
        tool_args_match_overrides=rules)
    ok = [r for r in card.rows if match(
        outputs=r.outputs["messages"], reference_outputs=
        gold_messages(TASKS[r.example]))["score"]]
    hits = sum(r.scores["solved"] for r in ok)
    form = f"{mode} {args}{' + RULES' if rules else ''}"
    print(f"{form:24}{hits:3.0f} of {good:.0f} solved, "
          f"{len(ok) - hits:2.0f} of {180 - good:.0f} others")
print("accepted, not solved:", *[f"{r.example}:{r.repetition}"
      for r in ok if not r.scores["solved"]])
