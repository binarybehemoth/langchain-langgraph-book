"""One small job, three sizes of model, and a cascade."""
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

from typing import Literal

from larch.models import get_model
from larch.shop import gold
from pydantic import BaseModel

from ch51.harness import run_experiment

NAMES = tuple(sorted({t.category for t in gold.tickets}))


class Triage(BaseModel):
    """Labels for one support ticket."""
    category: Literal[NAMES]
    urgency: Literal["low", "normal", "high", "urgent"]


DATA = [{"id": t.ticket_id, "inputs": {"text": t.text},
         "outputs": {"category": t.category}, "metadata": {}}
        for t in gold.tickets]


def right(outputs, reference_outputs):
    return outputs.get("category") == \
        reference_outputs["category"]


def readable(outputs):          # unparsed replies crash
    return "category" in outputs


def job(model):
    def target(inputs):
        return model.invoke(inputs["text"]).model_dump()
    return target


def size(name):                 # one size, seed 0
    return get_model(name, seed=0).with_structured_output(Triage)


cascade = size("sim-weak").with_fallbacks([size(None)])
print(f"{'':15}readable  right (95% interval)  USD/1,000")
for name, model in {"sim-weak": size("sim-weak"),
                    "sim": size(None),
                    "sim-strong": size("sim-strong"),
                    "weak, then sim": cascade}.items():
    e = run_experiment(job(model), DATA, [right, readable])
    ok, usd = e.estimate("right"), e.estimate("usd").mean
    print(f"{name:15}{e.estimate('readable').mean:7.0%}   "
          f"{ok.mean:.0%} ({ok.low:.0%} to {ok.high:.0%})"
          f"{1000 * usd:16.3f}")
