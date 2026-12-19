"""What a conversation costs: tokens in and out, priced."""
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

from langgraph.checkpoint.memory import InMemorySaver

from larch.cost import cost
from larch.models import get_model

from ch21.support_agent import build_agent
from ch52.shop_agent import scorecard as card
from ch63.desk.agent import build
from ch63.desk.evaluate import Staffed, typed
from ch63.desk.policy import decide

PRICED = ("gpt-6-luna", "claude-opus-5-5")   # larch.cost.PRICES


def plain(shop, seed):
    return build_agent(get_model(seed=seed), shop=shop)


def desk(shop, seed):
    agent = build(shop, model=get_model(seed=seed),
                  checkpointer=InMemorySaver())
    return Staffed(agent, decide, [], typed)


for name, make in (("plain", plain), ("signed in", desk)):
    runs = card(make, name=name, repetitions=2).rows
    used = [m.usage_metadata for r in runs
            for m in r.outputs["messages"]
            if m.type == "ai" and m.usage_metadata]
    per = {k: sum(u[k] for u in used) / len(runs)
           for k in ("input_tokens", "output_tokens")}
    print(f"{name}: {len(used) / len(runs):.2f} model calls,"
          f" {per['input_tokens']:,.0f} in,"
          f" {per['output_tokens']:,.0f} out per conversation")
    for model_id in PRICED:
        usd = 1000 * cost(per, model_id)
        print(f"  {model_id:16} USD {usd:6.2f} per 1,000")
