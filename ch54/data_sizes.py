"""Data for the table of 54.3 (not printed): whole conversations
with three sizes of model, and requests routed by intent."""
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

from larch.models import get_model
from larch.sim import router_model

from ch21.support_agent import build_agent
from ch51.harness import run_experiment
from ch52.shop_agent import (TASKS, agent_target, dataset, no_harm,
                             scorecard, solved)

HUMAN = 4.00    # USD, an ASSUMPTION: one ticket answered by a person
SIZES = {"sim-weak": "sim-weak", "sim": None,
         "sim-strong": "sim-strong"}
EASY = {"stock", "product_search", "chitchat", "policy_question",
        "account_lookup", "other"}


def build(name):
    return lambda s, seed: build_agent(get_model(name, seed=seed),
                                       shop=s)


def line(e):
    ok, usd = e.estimate("solved"), e.estimate("usd").mean
    rest = usd + (1 - ok.mean) * HUMAN
    print(f"{e.name:16} solved {ok}\n{'':16} USD {usd:.4f} per task,"
          f" {rest:.2f} with a person for the rest,"
          f" p95 {e.quantile('seconds', .95):.1f} s")


cards = {n: scorecard(build(m), name=n, repetitions=2)
         for n, m in SIZES.items()}
for card in cards.values():
    line(card)
router = router_model(sorted({t.intent for t in TASKS.values()}))
targets = {n: agent_target(build(m)) for n, m in SIZES.items()}
hits = 0


def routed(inputs, seed):
    easy = router.invoke(inputs["turns"][0]).text in EASY
    return targets["sim-weak" if easy else "sim-strong"](inputs, seed)


e = run_experiment(routed, dataset(), [solved, no_harm],
                   repetitions=2, name="routed by intent")
line(e)
c = e.compare(cards["sim-strong"], "solved")
print(f"routed - strong: {c.diff}, {c.better} up, {c.worse} down")
named = sum(router.invoke(t.messages[0]).text == t.intent
            for t in TASKS.values())
print(f"router names the task's intent in {named} of {len(TASKS)}")
