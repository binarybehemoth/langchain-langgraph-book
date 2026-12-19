"""Task t28 three times: the calls, the two grades, one answer."""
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

import textwrap

import larch
from larch.models import get_model

from ch21.support_agent import build_agent
from ch52.shop_agent import (agent_target, calls_of, dataset,
                             facts_ok, solved)


def build(shop, seed):
    return build_agent(get_model(seed=seed), shop=shop)


t28 = dataset(id="t28")[0]
target = agent_target(build)
for seed in (0, 1, 2):
    larch.reset()                       # fresh clock and shop
    out = target(t28["inputs"], seed)
    names = ", ".join(name for name, _ in calls_of(out))
    print(f"seed {seed}: {names}; solved "
          f"{solved(out, t28['outputs'])}, facts_ok "
          f"{facts_ok(out, t28['outputs'])}")
    if seed == 0:
        first = out["answer"]
print(textwrap.fill(first, 66))
