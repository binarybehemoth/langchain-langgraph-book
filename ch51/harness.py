"""Experiments without a platform.

A dataset is a list of examples with the keys LangSmith uses:
{"id", "inputs", "outputs", "metadata"}. A target turns inputs
into outputs. An evaluator is a function with any of the three
parameters inputs, outputs, reference_outputs.

Like every file of Chapter 51, the module first removes API keys
from its own process and points LangSmith's endpoints at this
machine, so that nothing it runs can reach a hosted service.
"""
import os
import re

_KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"  # a real model's stay
_OFF = _KEYS + "^OTEL_|^LANG(SMITH|CHAIN)_(?!ENDPOINT$)"
for _name in list(os.environ):  # 1. no key, no tracing setting
    if re.search(_OFF, _name):
        del os.environ[_name]
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"
_LOCAL = "http://127.0.0.1:"
for _name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
    if not os.environ.get(_name, "").startswith(_LOCAL):
        os.environ[_name] = _LOCAL + "9"      # 2. discard port

import inspect
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import product
from math import comb, nan
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from langchain_core.callbacks import get_usage_metadata_callback

import larch
from larch import clock
from larch.bench import wilson
from larch.cost import cost_by_model

MEASURED = ("seconds", "tokens", "usd")
RESAMPLES = 4000


class Estimate(NamedTuple):
    """A mean with its 95% interval over n examples."""
    mean: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        if not self.n:
            return "not graded"
        mean, low, high = (
            f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"
            for v in self[:3])
        return f"{mean} ({low} to {high}, n={self.n})"


class Comparison(NamedTuple):
    """Candidate minus baseline, on the same examples."""
    diff: Estimate
    better: int             # examples the candidate does better
    worse: int
    p: float                # two-sided sign test


@dataclass
class Row:
    """One run of the target on one example."""
    example: str
    repetition: int
    metadata: dict
    outputs: dict = field(default_factory=dict)
    scores: dict[str, float | None] = field(default_factory=dict)
    comments: dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0
    tokens: int = 0
    usd: float = 0.0
    error: str = ""


def resample(values: Sequence[float]) -> tuple[float, float]:
    """95% interval of the mean: draw the examples again."""
    x = np.asarray(values, dtype=float)
    pick = np.random.default_rng(0).integers(
        0, len(x), (RESAMPLES, len(x)))
    low, high = np.quantile(x[pick].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def sign_test(better: int, worse: int) -> float:
    """Two-sided p of a split this uneven if both were equal."""
    n, least = better + worse, min(better, worse)
    tail = sum(comb(n, k) for k in range(least + 1))
    return min(1.0, 2 * tail / 2 ** n)


def estimate(values: Sequence[float]) -> Estimate:
    """One value per example; Wilson when all are 0 or 1."""
    x = [float(v) for v in values]
    if not x:
        return Estimate(nan, nan, nan, 0)
    n, total = len(x), sum(x)
    span = (wilson(total, n) if set(x) <= {0.0, 1.0}
            else resample(x))
    return Estimate(total / n, *span, n)


class Experiment:
    """The rows of one experiment and the numbers in them."""

    def __init__(self, name: str, rows: list[Row]) -> None:
        self.name, self.rows = name, rows
        self.keys = list(dict.fromkeys(
            k for r in rows for k in r.scores))

    def per_example(self, key: str, **where: Any
                    ) -> dict[str, float]:
        """Mean over the repetitions, for every example."""
        found: dict[str, list[float]] = {}
        for r in self.rows:
            if any(r.metadata.get(k) != v
                   for k, v in where.items()):
                continue
            if key in MEASURED:
                value = getattr(r, key)
            else:           # a crash is a failure, not a gap
                value = 0.0 if r.error else r.scores.get(key)
            if value is not None:
                found.setdefault(r.example, []).append(value)
        return {k: sum(v) / len(v) for k, v in found.items()}

    def estimate(self, key: str, **where: Any) -> Estimate:
        """For example e.estimate("correct", type="fact")."""
        values = list(self.per_example(key, **where).values())
        if key in MEASURED and values:      # never Wilson here
            return Estimate(sum(values) / len(values),
                            *resample(values), len(values))
        return estimate(values)

    def quantile(self, key: str, q: float) -> float:
        """For example e.quantile("seconds", 0.95), over runs."""
        return float(np.quantile(
            [getattr(r, key) for r in self.rows], q))

    def compare(self, baseline: "Experiment", key: str
                ) -> Comparison:
        """This experiment minus another, example by example."""
        new = self.per_example(key)
        old = baseline.per_example(key)
        d = [new[k] - old[k] for k in old if k in new]
        if not d:
            return Comparison(estimate([]), 0, 0, 1.0)
        better = sum(x > 0 for x in d)
        worse = sum(x < 0 for x in d)
        mean = Estimate(sum(d) / len(d), *resample(d), len(d))
        return Comparison(mean, better, worse,
                          sign_test(better, worse))

    def failures(self, key: str) -> list[Row]:
        """Runs that crashed or scored below one half."""
        low = [r for r in self.rows if r.error or (
            r.scores.get(key) is not None
            and r.scores[key] < 0.5)]
        return low

    def table(self) -> str:
        """One line per score and measurement."""
        crashed = sum(bool(r.error) for r in self.rows)
        lines = [f"{self.name}: {len(self.rows)} runs, "
                 f"{crashed} crashed"]
        lines += [f"  {key[:12]:12} {self.estimate(key)}"
                  for key in [*self.keys, *MEASURED]]
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        """Scores and measurements; the outputs are left out."""
        rows = [asdict(r) | {"outputs": {}} for r in self.rows]
        Path(path).write_text(json.dumps(
            {"name": self.name, "rows": rows}, indent=1), "utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Experiment":
        data = json.loads(Path(path).read_text("utf-8"))
        return cls(data["name"], [Row(**r) for r in data["rows"]])


def grade(row: Row, example: dict,
          evaluators: Sequence[Callable]) -> None:
    """Call every evaluator with the arguments it asks for."""
    have = {"inputs": example["inputs"], "outputs": row.outputs,
            "reference_outputs": example.get("outputs")}
    for evaluator in evaluators:
        key = getattr(evaluator, "__name__", "score")
        want = inspect.signature(evaluator).parameters
        try:
            results = evaluator(
                **{k: v for k, v in have.items() if k in want})
        except Exception as error:      # None: not graded
            results = {"key": key, "score": None, "comment":
                       f"{type(error).__name__}: {error}"}
        if not isinstance(results, list):
            results = [results]
        for r in results:
            r = r if isinstance(r, dict) else {"score": r}
            name, score = r.get("key") or key, r.get("score")
            row.scores[name] = (None if score is None
                                else float(score))
            row.comments[name] = str(r.get("comment") or "")


def spent(usage: dict) -> tuple[int, float]:
    """Tokens and USD in {model: usage}; NaN USD if unpriced."""
    tokens = sum(u.get("total_tokens", 0) for u in usage.values())
    try:
        return tokens, cost_by_model(usage)
    except KeyError:                    # a model without a price
        return tokens, nan


def run_experiment(
    target: Callable[..., dict], dataset: Sequence[dict],
    evaluators: Sequence[Callable], *, repetitions: int = 1,
    name: str = "experiment",
    fresh: Callable[[], Any] = larch.reset,
    now: Callable[[], float] = clock.elapsed,
) -> Experiment:
    """Run the target on every example and grade the result.

    target(inputs) or target(inputs, seed); the seed is the
    number of the repetition. fresh() is called before each run.
    """
    if len(inspect.signature(target).parameters) == 1:
        target = partial(_unseeded, target)
    rows = []
    with get_usage_metadata_callback() as used:   # one hook
        for seed, e in product(range(repetitions), dataset):
            row = Row(e["id"], seed, e.get("metadata") or {})
            rows.append(row)
            fresh()
            tokens, usd = spent(used.usage_metadata)
            start = now()
            try:
                row.outputs = target(e["inputs"], seed)
            except Exception as error:
                row.error = f"{type(error).__name__}: {error}"
            row.seconds = now() - start
            end = spent(used.usage_metadata)
            row.tokens, row.usd = end[0] - tokens, end[1] - usd
            if not row.error:
                grade(row, e, evaluators)
    return Experiment(name, rows)


def _unseeded(target: Callable[[dict], dict], inputs: dict,
              seed: int) -> dict:
    """A target without a seed ignores the repetition number."""
    return target(inputs)
