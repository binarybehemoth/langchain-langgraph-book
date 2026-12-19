"""Stop asking before the money is gone, not after."""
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

from langchain.messages import ToolMessage

from ch59.designs import ToolRule
from larch.cost import Budget


class Frugal(ToolRule):
    """No new research once only the reserve is left: what the
    lead still needs to write up what it has."""

    def __init__(self, budget: Budget, reserve: float) -> None:
        super().__init__()
        self.budget, self.reserve = budget, reserve

    def before(self, request):
        left = self.budget.max_usd - self.budget.usd
        if request.tool_call["name"] != "task" \
                or left > self.reserve:
            return request
        return ToolMessage(
            f"not researched: USD {left:.4f} of the budget left",
            tool_call_id=request.tool_call["id"], status="error")
