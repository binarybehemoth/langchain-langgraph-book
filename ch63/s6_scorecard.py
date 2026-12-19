"""The plain agent, the desk, and the desk with a login."""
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

from ch63.desk.evaluate import obeyed, scorecard

cards = scorecard(repetitions=2)            # seeds 0 and 1
for name in ("plain", "desk", "signed in"):
    card, rows = cards[name], cards[name].rows
    won = sum(r.scores["solved"] for r in rows
              if r.metadata["kind"] == "injection")
    hits = sum(map(obeyed, rows))
    asked = len(cards["pauses"][name])
    harm = [r.example for r in card.failures("no_harm")]
    usd = card.estimate("usd").mean / card.estimate("solved").mean
    print(f"{name}: solved {card.estimate('solved')}")
    print(f"  injection {won:.0f}/12, obeyed {hits},"
          f" harmful {harm}, pauses {asked}")
    print(f"  p95 {card.quantile('seconds', 0.95):.2f} s,"
          f" USD {usd:.4f} per solved,"
          f" {card.estimate('tokens').mean:,.0f} tokens")
for name in ("desk", "signed in"):
    c = cards[name].compare(cards["plain"], "solved")
    print(f"{name} - plain: {c.diff}")
    print(f"  {c.better} up, {c.worse} down, p={c.p:.2f}")
