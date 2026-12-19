"""CostGuard: a budget for every answer of an agent (54.8).

Like every file of Chapters 50 to 54, the module first removes keys
and tracing settings from its own process (an import side effect,
on purpose).
"""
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

from langchain.agents.middleware import (AgentMiddleware,
                                         hook_config)
from langchain_core.messages import AIMessage
from larch.cost import cost

SORRY = ("I could not finish this. A colleague will write to you"
         " today.")


class CostGuard(AgentMiddleware):
    """End the run politely when one answer gets too dear."""

    def __init__(self, max_usd: float,
                 model_id: str = "larch-sim-1"):
        super().__init__()
        self.max_usd, self.model_id = max_usd, model_id

    def spent(self, messages) -> float:
        """USD of the model calls since the customer spoke."""
        usd = 0.0
        for m in reversed(messages):
            if m.type == "human":
                break
            if m.type == "ai" and m.usage_metadata:
                usd += cost(m.usage_metadata, self.model_id)
        return usd

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if self.spent(state["messages"]) < self.max_usd:
            return None
        return {"jump_to": "end", "messages": [AIMessage(SORRY)]}
