"""Prices of models, the cost of token usage, a budget guard.

PRICES maps a model id to (input price, output price, date read)
with prices in USD per million tokens. The larch-sim models are
invented; the others are the list prices of the providers'
standard tiers as read on 2026-12-15. Prices change often: check
the providers' pages before you rely on them. NOTES names what a
single price cannot say, such as higher rates for long prompts,
which cost() does not apply.
"""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

READ = "2026-12-15"

PRICES: dict[str, tuple[float, float, str]] = {
    # invented models of this book (larch.sim)
    "larch-sim-1": (0.50, 1.50, READ),
    "larch-sim-1-mini": (0.10, 0.40, READ),
    "larch-sim-1-pro": (2.00, 8.00, READ),
    "larch-judge-1": (0.50, 1.50, READ),
    # OpenAI
    "gpt-6.3-astra": (8.00, 40.00, READ),
    "gpt-6.2-sol": (2.00, 10.00, READ),
    "gpt-6.1-sol": (2.00, 10.00, READ),
    "gpt-6.1-terra": (1.00, 5.00, READ),
    "gpt-6-luna": (0.10, 0.50, READ),
    # Anthropic
    "claude-fable-5-2": (8.00, 40.00, READ),
    "claude-opus-5-5": (4.00, 20.00, READ),
    "claude-sonnet-5-5": (2.00, 10.00, READ),
    "claude-haiku-5-5": (0.10, 0.50, READ),
    # Google
    "gemini-4-carbon": (4.00, 20.00, READ),
    "gemini-4-neon": (3.00, 15.00, READ),
    "gemini-4-hydrogen": (1.50, 7.50, READ),
    "gemini-3.8-flash": (0.75, 3.75, READ),
    "gemini-3.5-flash-lite": (0.30, 2.50, READ),
    # xAI
    "grok-4.7": (2.00, 6.00, READ),
    "grok-4.3": (1.25, 2.50, READ),
    # DeepSeek (peak-hour prices)
    "deepseek-v4-pro": (1.32, 3.96, READ),
    "deepseek-flash": (0.30, 1.20, READ),
}

LONG = "up to 272K input tokens; above that the whole request at "

NOTES: dict[str, str] = {
    "gpt-6.3-astra": LONG + "16 / 60",
    "gpt-6.2-sol": LONG + "4 / 15",
    "gpt-6.1-terra": LONG + "2 / 7.50",
    "gpt-6-luna": LONG + "0.20 / 0.75",
    "claude-haiku-5-5": "from this price; more above 100K-token "
                        "prompts",
    "gemini-3.8-flash": "until 2026-12-31; then 1.50 / 7.50",
    "grok-4.7": "double for prompts of 200K tokens or more",
    "deepseek-v4-pro": "peak price; half off-peak",
    "deepseek-flash": "peak price; half off-peak",
}


def price(model_id: str) -> tuple[float, float]:
    """(input, output) USD per million tokens for a model id.

    Accepts "provider:model" strings and dated ids such as
    "gpt-6-luna-2026-11-02" (the longest known prefix wins).
    """
    name = model_id.split(":", 1)[-1].strip().lower()
    if name in PRICES:
        p = PRICES[name]
        return p[0], p[1]
    known = [k for k in PRICES if name.startswith(k)]
    if not known:
        raise KeyError(
            f"no price for {model_id!r}; add it to "
            "larch.cost.PRICES or pass prices to Budget"
        )
    p = PRICES[max(known, key=len)]
    return p[0], p[1]


def _usage_of(usage: Any) -> dict[str, Any]:
    if isinstance(usage, AIMessage):
        return dict(usage.usage_metadata or {})
    return dict(usage or {})


def cost(usage: Any, model_id: str) -> float:
    """USD cost of a usage dict (or of an AIMessage's usage)."""
    u = _usage_of(usage)
    p_in, p_out = price(model_id)
    n_in = u.get("input_tokens", 0)
    n_out = u.get("output_tokens", 0)
    return (n_in * p_in + n_out * p_out) / 1_000_000


def cost_by_model(usage_by_model: dict[str, Any]) -> float:
    """Total cost of {model: usage}, as gathered by
    UsageMetadataCallbackHandler."""
    return sum(cost(u, m) for m, u in usage_by_model.items())


class BudgetExceeded(RuntimeError):
    """Raised when a Budget's dollar or token cap is passed."""


class Budget(BaseCallbackHandler):
    """A callback that adds up usage and stops at a cap.

    Pass it in `config={"callbacks": [budget]}`. After each model
    call it adds the call's tokens and cost; when a cap is passed
    it raises BudgetExceeded, and it refuses new calls once the
    budget is spent. Cached answers cost nothing.
    """

    raise_error = True  # let BudgetExceeded stop the run

    def __init__(
        self,
        max_usd: float | None = None,
        max_tokens: int | None = None,
        prices: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__()
        self.max_usd = max_usd
        self.max_tokens = max_tokens
        self.prices = dict(prices or {})
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usd = 0.0
        self.by_model: dict[str, dict[str, float]] = {}
        self.unpriced: set[str] = set()
        self._lock = threading.Lock()

    @property
    def tokens(self) -> int:
        """Input plus output tokens so far."""
        return self.input_tokens + self.output_tokens

    def _price(self, model: str) -> tuple[float, float] | None:
        if model in self.prices:
            return self.prices[model]
        try:
            return price(model)
        except KeyError:
            self.unpriced.add(model)
            return None

    def _over(self) -> str | None:
        if self.max_usd is not None and self.usd > self.max_usd:
            return (f"spent USD {self.usd:.4f} of a USD "
                    f"{self.max_usd:.4f} budget")
        if self.max_tokens is not None and \
                self.tokens > self.max_tokens:
            return (f"used {self.tokens} of a {self.max_tokens}-"
                    "token budget")
        return None

    def on_chat_model_start(self, serialized: Any, messages: Any,
                            **kwargs: Any) -> None:
        """Refuse new calls once the budget is spent."""
        spent = (self.max_usd is not None
                 and self.usd >= self.max_usd) or (
            self.max_tokens is not None
            and self.tokens >= self.max_tokens)
        if spent:
            raise BudgetExceeded(
                "budget already spent: " + self.report())

    def on_llm_end(self, response: LLMResult,
                   **kwargs: Any) -> None:
        """Add the usage of a finished call; stop at the cap."""
        for gens in response.generations:
            for gen in gens:
                if isinstance(gen, ChatGeneration):
                    self._add(gen.message)
        reason = self._over()
        if reason:
            raise BudgetExceeded(reason)

    def _add(self, message: Any) -> None:
        if not isinstance(message, AIMessage):
            return
        usage = message.usage_metadata or {}
        model = message.response_metadata.get(
            "model_name", "unknown")
        n_in = usage.get("input_tokens", 0)
        n_out = usage.get("output_tokens", 0)
        free = usage.get("total_cost") == 0  # a cache hit
        p = None if free else self._price(model)
        usd = 0.0 if p is None else (
            n_in * p[0] + n_out * p[1]) / 1_000_000
        with self._lock:
            self.calls += 1
            self.input_tokens += n_in
            self.output_tokens += n_out
            self.usd += usd
            row = self.by_model.setdefault(
                model, {"calls": 0, "input_tokens": 0,
                        "output_tokens": 0, "usd": 0.0})
            row["calls"] += 1
            row["input_tokens"] += n_in
            row["output_tokens"] += n_out
            row["usd"] += usd

    def report(self) -> str:
        """One line per model and a total, within 66 columns."""
        lines = [f"{'model':<20}{'calls':>6}{'in':>9}{'out':>9}"
                 f"{'USD':>12}"]
        for model, r in sorted(self.by_model.items()):
            lines.append(
                f"{model[:20]:<20}{r['calls']:>6}"
                f"{r['input_tokens']:>9}{r['output_tokens']:>9}"
                f"{r['usd']:>12.6f}")
        lines.append(
            f"{'total':<20}{self.calls:>6}{self.input_tokens:>9}"
            f"{self.output_tokens:>9}{self.usd:>12.6f}")
        caps = []
        if self.max_usd is not None:
            caps.append(f"USD {self.max_usd}")
        if self.max_tokens is not None:
            caps.append(f"{self.max_tokens} tokens")
        if caps:
            lines.append("cap: " + ", ".join(caps))
        if self.unpriced:
            lines.append("no price for: " + ", ".join(
                sorted(self.unpriced)))
        return "\n".join(lines)
