"""Planned failures and rate limits for the local endpoint.

A `Fault` makes one numbered request fail in a chosen way. A
`RateLimiter` refuses requests beyond `rpm` requests or `tpm`
tokens in any 60 seconds of the virtual clock, with the 429
answer and the `x-ratelimit-*` headers that providers send.

Time: the window runs on `larch.clock`, but clients wait in real
seconds. So `retry-after` is the virtual wait times `scale` (real
seconds per virtual second, 0.02 unless `serve(real_delay=...)`
says otherwise), and a client that comes back after waiting that
long finds the virtual clock moved on by the full virtual wait.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from larch import clock
from larch.wire.protocol import WireError

WINDOW = 60.0  # seconds (virtual) for rpm and tpm


@dataclass(frozen=True)
class Fault:
    """A planned failure of request number `at` (1 = first).

    status:           answer with this HTTP status (429, 500, ...)
    retry_after:      value of the retry-after header, in seconds
    delay:            wait this many real seconds before answering
    cut_stream_after: drop the connection after this many stream
                      chunks (a plain response is cut in half)
    malformed:        answer 200 with broken JSON
    message:          error message instead of the default one
    """

    at: int
    status: int | None = None
    retry_after: float | None = None
    delay: float = 0.0
    cut_stream_after: int | None = None
    malformed: bool = False
    message: str | None = None

    def error(self) -> WireError:
        """The WireError this fault answers with."""
        status = self.status or 500
        headers = {}
        if self.retry_after is not None:
            headers["retry-after"] = f"{self.retry_after:g}"
        if status == 429:
            kind, code = "requests", "rate_limit_exceeded"
            text = "Rate limit reached (injected fault)."
        elif status >= 500:
            kind, code = "server_error", None
            text = f"The server failed (injected fault {status})."
        else:
            kind, code = "invalid_request_error", None
            text = f"Injected fault with status {status}."
        return WireError(status, self.message or text, kind=kind,
                         code=code, headers=headers)


def duration(seconds: float) -> str:
    """Format seconds as providers do: '1.5s', '2m3.0s'."""
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m{seconds % 60:.1f}s"


class RateLimiter:
    """At most `rpm` requests, `tpm` tokens per 60 virtual s."""

    def __init__(
        self,
        rpm: int | None = None,
        tpm: int | None = None,
        scale: float = clock.SCALE,
    ) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self.scale = scale  # real seconds per virtual second
        self.entries: list[list[float]] = []  # [time, tokens]
        self._lock = threading.Lock()
        # (real start, real wait, virtual time) promised by a 429
        self._promise: tuple[float, float, float] | None = None

    def _keep_promise(self) -> None:
        """Move the clock on if the client waited as told."""
        if self._promise is None:
            return
        start, wait, target = self._promise
        if time.monotonic() - start >= 0.8 * wait:
            self._promise = None
            ahead = target - clock.elapsed()
            if ahead > 0:
                clock.advance(ahead)

    def _expire(self, now: float) -> None:
        self.entries = [e for e in self.entries
                        if e[0] + WINDOW > now]

    def _wait(self, now: float, need: int) -> tuple[float, str]:
        """Virtual seconds until `need` more tokens fit."""
        waits = [(0.0, "")]
        if self.rpm and len(self.entries) >= self.rpm:
            oldest = self.entries[len(self.entries) - self.rpm][0]
            waits.append((oldest + WINDOW - now, "requests"))
        if self.tpm:
            excess = sum(e[1] for e in self.entries) + need
            excess -= self.tpm
            for t, n in self.entries:
                if excess <= 0:
                    break
                excess -= n
                if excess <= 0:
                    waits.append((t + WINDOW - now, "tokens"))
        return max(waits)

    def headers(self) -> dict[str, str]:
        """The x-ratelimit-* headers for the current window."""
        now = clock.elapsed()
        reset = (self.entries[0][0] + WINDOW - now
                 if self.entries else 0.0)
        out = {}
        if self.rpm:
            left = max(0, self.rpm - len(self.entries))
            out["x-ratelimit-limit-requests"] = str(self.rpm)
            out["x-ratelimit-remaining-requests"] = str(left)
            out["x-ratelimit-reset-requests"] = duration(reset)
        if self.tpm:
            used = int(sum(e[1] for e in self.entries))
            left = max(0, self.tpm - used)
            out["x-ratelimit-limit-tokens"] = str(self.tpm)
            out["x-ratelimit-remaining-tokens"] = str(left)
            out["x-ratelimit-reset-tokens"] = duration(reset)
        return out

    def admit(self, need: int) -> list[float]:
        """Admit a request of `need` tokens or raise a 429.

        Returns the window entry; add the completion tokens to
        `entry[1]` when the answer is known.
        """
        with self._lock:
            self._keep_promise()
            now = clock.elapsed()
            self._expire(now)
            if self.tpm and need > self.tpm:
                raise WireError(
                    429, f"Request too large: {need} tokens, "
                    f"limit {self.tpm} per minute.",
                    kind="tokens", code="rate_limit_exceeded",
                    headers={**self.headers(),
                             "x-should-retry": "false"})
            wait, kind = self._wait(now, need)
            if wait > 0:
                real = wait * self.scale
                start = time.monotonic()
                self._promise = (start, real, now + wait)
                limit = self.rpm if kind == "requests" else (
                    self.tpm)
                raise WireError(
                    429, f"Rate limit reached: {limit} {kind} "
                    f"per minute. Try again in {wait:.1f}s "
                    "(virtual).",
                    kind=kind, code="rate_limit_exceeded",
                    headers={**self.headers(),
                             "retry-after": f"{real:.3f}"})
            entry = [now, float(need)]
            self.entries.append(entry)
            return entry
