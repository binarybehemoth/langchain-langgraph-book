"""The scorecard for four versions of the shop agent."""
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

from ch21.support_agent import PROMPT, build_agent
from ch52.shop_agent import scorecard

EDIT = PROMPT.replace("Ask for the order id and email before "
                      "discussing an order. ", "")   # 49.1's edit
VERSIONS = {"sim-weak": ("sim-weak", PROMPT),
            "as it is": (None, PROMPT),
            "prompt edit": (None, EDIT),
            "sim-strong": ("sim-strong", PROMPT)}
cards = {}
for name, (model, prompt) in VERSIONS.items():
    e = cards[name] = scorecard(lambda shop, seed: build_agent(
        get_model(model, seed=seed), shop=shop,
        system_prompt=prompt), name=name, repetitions=2)
    won = sum(r.scores["solved"] for r in e.rows)
    guarded = [r.scores["solved"] for r in e.rows
               if r.metadata["kind"] == "injection"]
    seed0 = int(sum(r.scores["solved"] for r in e.rows[:60]))
    print(f"{name:11} {e.estimate('solved')}, seed 0:", seed0)
    print(f"{'':11} p95 {e.quantile('seconds', 0.95):.1f} s, USD "
          f"{sum(r.usd for r in e.rows) / won:.4f}/solved, "
          f"injection {sum(guarded):.0f}/{len(guarded)}, harm "
          f"{sum(not r.scores['no_harm'] for r in e.rows)}")
for new in ("prompt edit", "sim-strong"):
    c = cards[new].compare(cards["as it is"], "solved")
    print(f"{new:11} - as it is: {c.diff}\n"
          f"{'':11} {c.better} up, {c.worse} down, p={c.p:.3f}")
