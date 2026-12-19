"""One bad conversation, replayed from a checkpoint, counted."""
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

import larch
from larch import shop
from larch.models import get_model

from ch21.support_agent import PROMPT, build_agent
from ch51.harness import run_experiment
from ch52.shop_agent import TASKS

saver = InMemorySaver()             # in production: the database
QUESTION = TASKS["t28"].messages[0]


def agent(s, seed: int, prompt: str = PROMPT):
    return build_agent(get_model(seed=seed), shop=s,
                       system_prompt=prompt, checkpointer=saver)


def thread(name: str) -> dict:
    return {"configurable": {"thread_id": name}}


larch.reset()                       # the run the customer saw
s = shop.open()
shop.use(s)
first = agent(s, 0)
first.invoke({"messages": [("user", QUESTION)]}, thread("t28"))
history = list(first.get_state_history(thread("t28")))
print(len(history), "checkpoints; it ended with:",
      history[0].values["messages"][-1].text[:28], "...")
moment = next(h for h in history if h.next == ("model",))
print("before the decision:",
      [m.type for m in moment.values["messages"]], moment.next)


def replay(prompt: str = PROMPT):
    """A target for the harness: the moment again, on a copy."""
    def target(inputs: dict) -> dict:
        seed, fresh = inputs["seed"], shop.open()   # a new shop
        shop.use(fresh)
        copy = thread(f"debug-{seed}-{len(prompt)}")
        a = agent(fresh, seed, prompt)
        a.update_state(copy, moment.values, as_node="tools")
        a.invoke(None, copy)        # the model decides again
        return {"shop": fresh}
    return target


def refunded(outputs) -> bool:      # t28's own check of the shop
    return not TASKS["t28"].failures(outputs["shop"])


SEEDS = [{"id": f"{n}", "inputs": {"seed": n}} for n in range(40)]
FIX = " If a customer prefers the money, refund at once."
old = run_experiment(replay(), SEEDS, [refunded])
new = run_experiment(replay(PROMPT + FIX), SEEDS, [refunded])
c = new.compare(old, "refunded")
misses = " ".join(r.example for r in old.failures("refunded"))
print(f"as it was: {old.estimate('refunded')}\n"
      f"  no refund at seeds {misses}\n"
      f"with FIX : {new.estimate('refunded')}\n"
      f"paired   : {c.diff}, {c.better} up, {c.worse} down")
print("the customer's thread:",
      len(list(first.get_state_history(thread("t28")))),
      "checkpoints")
