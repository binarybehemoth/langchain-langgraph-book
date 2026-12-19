"""A system prompt built from the situation (24.3)."""
import re

from langchain.agents.middleware import (ModelRequest,
                                         dynamic_prompt)

from ch21.support_agent import PROMPT

__all__ = ["RULES", "prompt_for", "situation"]

RULES, POLICIES = PROMPT.split("\n\n")          # 49 + 288 tokens
HEAD, TEXT = POLICIES.split(": ", 1)
NOTES = re.split(r"(?<=\.) (?=[A-Z0-9])", " ".join(TEXT.split()))
COMMON = {w[:5] for w in "with within days business order "
          "other after before your more".split()}


def stems(text: str) -> set[str]:        # "refunds" -> "refun"
    words = re.findall(r"[a-z]{4,}", text.lower())
    return {w[:5] for w in words} - COMMON


def prompt_for(said: str) -> str:
    notes = [n for n in NOTES if stems(n) & stems(said)]
    head = f"\n\n{HEAD}: " if notes else ""
    return RULES + head + " ".join(notes)


@dynamic_prompt
def situation(request: ModelRequest) -> str:   # before every call
    return prompt_for(" ".join(m.text for m in request.messages))
