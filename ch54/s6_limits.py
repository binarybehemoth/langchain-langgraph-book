"""Eight workers share one key with a limit on tokens a minute."""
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

import threading
from collections import deque

import larch
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from larch import clock, tokens, wire
from larch.shop import gold

LIMIT = 4_000                   # tokens per minute, one key
TEXTS = [t.text for t in gold.tickets[:60]]


class TokensPerMinute:
    """Wait until `need` more tokens fit into the last 60 s."""

    def __init__(self, limit):
        self.limit, self.sent = limit, deque()
        self.lock = threading.Lock()

    def wait(self, need):
        with self.lock:
            while True:
                now = clock.elapsed()
                while self.sent and self.sent[0][0] <= now - 60:
                    self.sent.popleft()     # older than a minute
                used = sum(n for _, n in self.sent)
                if used + need <= self.limit:
                    break
                pause = self.sent[0][0] + 60 - now
                clock.advance(max(pause, 0.01))  # never less
            entry = [clock.elapsed(), need]
            self.sent.append(entry)
            return entry


def run(label, port, limiter=None, retries=0):
    larch.reset()

    def ask(text):
        if limiter:             # the text and room for the answer
            entry = limiter.wait(tokens.count(text) + 200)
        reply = llm.invoke(text)
        if limiter:             # the bill replaces the estimate
            entry[1] = reply.usage_metadata["total_tokens"]
        return reply

    with wire.serve(tpm=LIMIT, port=port) as srv:
        llm = ChatOpenAI(model="larch-sim-1", api_key="made-up",
                         base_url=srv.base_url, timeout=30,
                         seed=0, max_retries=retries)
        out = RunnableLambda(ask).batch(
            TEXTS, {"max_concurrency": 8}, return_exceptions=True)
    done = [r for r in out if not isinstance(r, Exception)]
    lost = "none" if len(done) == len(TEXTS) else "some"
    print(f"{label:12} {lost} lost")
    return srv.calls, sum(r.usage_metadata["total_tokens"]
                          for r in done)


run("nothing done", 21541)
run("two retries", 21542, retries=2)        # the SDK's default
requests, used = run("a limiter", 21543, TokensPerMinute(LIMIT))
print(f"with the limiter: {requests} requests, {used:,} tokens")
