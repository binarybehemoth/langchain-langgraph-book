"""Which dashboard numbers move when something breaks?"""
import os
import re

# First lines of every file of this chapter: no trace and no key
# can leave this machine (50.3.1). A real model chosen with
# LARCH_MODEL keeps its own key; tracing variables always go.
KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from ch21.support_agent import PROMPT, build_agent
from langchain_core.callbacks import BaseCallbackHandler
from larch import bench
from larch.models import get_model

DROP = ("Ask for the order id and email before discussing an "
        "order. ")


class ToolErrors(BaseCallbackHandler):
    """What a dashboard calls the tool error rate."""

    def __init__(self):
        self.calls = self.errors = 0

    def on_tool_end(self, output, **kw):
        self.calls += 1
        self.errors += getattr(output, "status", "") == "error"

    def on_tool_error(self, error, **kw):
        self.calls += 1
        self.errors += 1


def pct(values, p):                   # nearest-rank percentile
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def as_it_is(shop, seed):
    return build_agent(get_model(seed=seed), shop=shop)

def prompt_edit(shop, seed):          # one sentence tidied away
    return build_agent(get_model(seed=seed), shop=shop,
                       system_prompt=PROMPT.replace(DROP, ""))

def flaky_orders(shop, seed):         # the service fails twice
    shop.fail_next(2, code="unavailable")
    return as_it_is(shop, seed)

def weaker_model(shop, seed):         # a cheaper model swapped in
    weak = get_model("sim-weak", seed=seed)
    return build_agent(weak, shop=shop)

print(f"{'':14}{'p50 s':>6}{'p95 s':>6}{'tokens':>8}"
      f"{'tool err':>9}  solved (95% interval)")
for build in (as_it_is, prompt_edit, flaky_orders, weaker_model):
    err = ToolErrors()
    report = bench.run_tasks(lambda shop, seed: build(
        shop, seed).with_config(callbacks=[err]))
    secs = [row.seconds for row in report.rows]
    tokens = report.mean("tokens_in") + report.mean("tokens_out")
    low, high = report.rate.interval
    print(f"{build.__name__:14}{pct(secs, .5):6.1f}"
          f"{pct(secs, .95):6.1f}{tokens:8,.0f}"
          f"{err.errors / err.calls:9.0%}  {report.rate.k}/60"
          f" ({low:.0%}-{high:.0%})")
