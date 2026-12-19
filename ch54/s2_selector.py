"""The tool selector of 54.2 on the scorecard of 52.6."""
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

from ch21.support_agent import build_agent
from ch24.tools import TopTools
from ch52.shop_agent import scorecard


def agent(shop, seed, middleware=()):
    return build_agent(get_model(seed=seed), shop=shop,
                       middleware=middleware)


base = scorecard(agent, name="all 12 tools", repetitions=2)
top = scorecard(lambda shop, seed: agent(
    shop, seed, [TopTools(8)]), name="TopTools(8)", repetitions=2)
for e in (base, top):
    print(f"{e.name:12} solved {e.estimate('solved')}")
c = top.compare(base, "solved")
print(f"{'difference':12} {c.diff}, {c.better} up,"
      f" {c.worse} down")
