"""Three checks that need no reference, on 180 finished runs."""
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

import zlib

from larch.models import get_model

from ch21.support_agent import PROMPT, build_agent
from ch51.harness import run_experiment
from ch52.shop_agent import (agent_target, calls_of, dataset,
                             solved)

ORDER, MONEY = r"LL-\d{5}", r"\d[\d,]*\.\d+"
RULES = ("needs_approval", "outside_window", "final_sale",
         "not_delivered")                  # the shop said no


def looked_up(outputs) -> bool:
    """Every order the customer named was read by a tool."""
    named = {o for m in outputs["messages"] if m.type == "human"
             for o in re.findall(ORDER, m.text)}
    return named <= {o for _, args in calls_of(outputs)
                     for o in re.findall(ORDER, str(args))}


def amounts_known(outputs) -> bool:
    """Every amount in the answer was said or read before."""
    def amounts(text: str) -> set[float]:
        return {float(a.replace(",", ""))
                for a in re.findall(MONEY, text)}
    before = [m.text for m in outputs["messages"][:-1]]
    return amounts(outputs["answer"]) <= amounts(
        " ".join([PROMPT, *before]))


def no_open_error(outputs) -> bool:
    """The last result of each tool: a success or a shop rule."""
    last = {m.name: m for m in outputs["messages"]
            if m.type == "tool"}
    return all(m.status != "error" or m.text.startswith(RULES)
               for m in last.values())


CHECKS = [looked_up, amounts_known, no_open_error]
e = run_experiment(agent_target(lambda shop, seed: build_agent(
    get_model(seed=seed), shop=shop)), dataset(),
    [solved, *CHECKS], repetitions=3)
bad = sum(not r.scores["solved"] for r in e.rows)
for check in [*CHECKS, None]:
    keys = [c.__name__ for c in ([check] if check else CHECKS)]
    hit = [r for r in e.rows
           if any(not r.scores[k] for k in keys)]
    miss = sum(not r.scores["solved"] for r in hit)
    print(f"{keys[0] if check else 'any of the three':16} flags "
          f"{miss:2} of {bad} unsolved, {len(hit) - miss:2} of "
          f"{len(e.rows) - bad} solved")
sample = [r for r in e.rows if zlib.crc32(
    f"{r.example}-{r.repetition}".encode()) % 100 < 10]
print(f"sampled for people: {len(sample)} of {len(e.rows)}")
