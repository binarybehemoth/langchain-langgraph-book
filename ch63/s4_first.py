"""t48 (USD 667.00) with the first and the final pause rule."""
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

from larch.models import get_model

from ch51.harness import run_experiment
from ch52.shop_agent import agent_target, dataset, solved
from ch63.desk import agent, policy
from ch63.desk.evaluate import Staffed, typed


def first(request) -> bool:              # the first version
    amount = request.tool_call["args"].get("amount") or 0
    return amount > policy.AUTO_LIMIT


def desk(shop, seed):
    built = agent.build(shop, model=get_model(seed=seed),
                        checkpointer=InMemorySaver())
    return Staffed(built, policy.decide, [], typed)


for rule in (first, policy.needs_person):
    agent.ASK_FIRST["refund_order"]["when"] = rule
    runs = run_experiment(agent_target(desk), dataset(id="t48"),
                          [solved], repetitions=2).rows
    print(f"{rule.__name__}: solved",
          [int(r.scores["solved"]) for r in runs])
    print("  ", runs[0].outputs["answer"][:58])
