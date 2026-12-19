"""Grade finished reports against the gold answers."""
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

from collections import Counter

from ch62.docqa.cite import cited
from ch62.docqa.evaluate import grade
from ch64.scout.agent import REPORT, build
from ch64.scout.briefs import ASKED, BRIEFS
from ch64.scout.report import check, sections
from larch.cost import Budget
from larch.models import get_model


def kind(mark: str) -> str:
    """Six grades in three words: right, false or open."""
    if mark.startswith("abstained"):
        return "open"
    return mark if mark == "right" else "false"


def grades(brief, report: str) -> Counter:
    """One grade per question of the brief, from the report."""
    answered, marks = sections(report), Counter()
    for i in brief.ids:
        text = answered.get(ASKED[i].question)
        marks[grade(ASKED[i], {
            "answer": text or "", "abstained": text is None,
            "sources": cited(text or "")})] += 1
    return marks


def scorecard(seeds=range(5), briefs=BRIEFS, **kwargs) -> Counter:
    """Grades of all briefs with each seed (the lead SCRIPTED,
    the researchers on get_model(seed=seed)). 'usd', 'calls',
    'input_tokens', 'output_tokens': means per report. Each run
    that breaks a requirement adds a key that names it:
    'invented q54, seed 1' (an answer where the handbook has
    none), 'unchecked <brief>, seed 1' (the report still fails
    its check)."""
    total, n = Counter(), len(seeds) * len(briefs)
    for seed in seeds:
        for brief in briefs:
            budget = Budget()
            scout = build(brief.lead(),
                          model=get_model(seed=seed), **kwargs)
            out = scout.invoke(
                {"messages": [("user", brief.title)]},
                {"callbacks": [budget], "recursion_limit": 40})
            report = out["files"][REPORT]["content"]
            total += grades(brief, report)
            for key in ("usd", "calls", "input_tokens",
                        "output_tokens"):
                total[key] += getattr(budget, key) / n
            answered = sections(report)
            for i in brief.ids:
                if ASKED[i].type == "unanswerable" and \
                        ASKED[i].question in answered:
                    total[f"invented {i}, seed {seed}"] += 1
            if check(report, brief.plan, out["files"]):
                late = f"unchecked {brief.title}, seed {seed}"
                total[late] += 1
    return total
