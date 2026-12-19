"""Retries and a fallback around the shop's agent (23.1.1)."""
import time
from textwrap import shorten

import larch
from langchain.agents.middleware import (
    ModelFallbackMiddleware, ModelRetryMiddleware)
from larch.models import scripted

from ch21.support_agent import build_agent

ASK = {"messages": [("user", "Where is LL-12006? "
                     "sofia.brandt@mailhaven.example")]}
backup = scripted("Backup: it is late.", loop=True)


def run(label, fails, *middleware):
    larch.reset()
    primary = scripted("Primary: it is late.", fail_on=fails)
    agent = build_agent(primary, middleware=middleware)
    start = time.perf_counter()
    text = agent.invoke(ASK)["messages"][-1].text
    print(f"{label} {time.perf_counter() - start:.0f} s, "
          f"{primary.calls} x {primary.last_turn.input_tokens:,} "
          f"tokens:", shorten(text, 40, placeholder="..."))


fast = dict(initial_delay=0.01)
run("A", [1, 2], ModelRetryMiddleware(jitter=False))
run("B", [1, 2, 3], ModelRetryMiddleware(**fast))
run("C", [1, 2, 3], ModelFallbackMiddleware(backup),
    ModelRetryMiddleware(**fast))
run("D", [1, 2, 3], ModelFallbackMiddleware(backup),
    ModelRetryMiddleware(**fast, on_failure="error"))
