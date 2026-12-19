"""The virtual clock of the Larch & Lantern world.

Model calls and shop services advance this clock instead of
waiting, so listings run in an instant and print the same times
on every machine. The world starts on Tuesday, 2026-12-01 at
09:00:00 shop-local time.

There is one clock for the whole process. Concurrent work adds
up: three calls in a batch advance it by the sum of their
latencies. To see real speed-ups from concurrency, ask for real
delays (`real=True`, or the environment variable
LARCH_REAL_DELAY=1): each virtual second then also waits
`SCALE` real seconds (0.02 by default), so a 2-second call
takes 40 ms of wall-clock time.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta

START = datetime(2026, 12, 1, 9, 0, 0)
SCALE = 0.02  # real seconds per virtual second (real delays)

_lock = threading.Lock()
_elapsed = 0.0  # virtual seconds since START


def now() -> datetime:
    """Return the current virtual time."""
    return START + timedelta(seconds=_elapsed)


def today() -> date:
    """Return the current virtual date."""
    return now().date()


def elapsed() -> float:
    """Return virtual seconds since the world started."""
    return _elapsed


def advance(seconds: float) -> datetime:
    """Move the clock forward and return the new time."""
    global _elapsed
    if seconds < 0:
        raise ValueError("the clock cannot go backwards")
    with _lock:
        _elapsed += seconds
        return START + timedelta(seconds=_elapsed)


def reset() -> None:
    """Set the clock back to the start of the world."""
    global _elapsed
    with _lock:
        _elapsed = 0.0


def real_delays() -> bool:
    """True when LARCH_REAL_DELAY=1 asks for real waiting."""
    return os.environ.get("LARCH_REAL_DELAY", "") == "1"


def _real_seconds(
    seconds: float, real: bool, scale: float | None
) -> float:
    if not (real or real_delays()):
        return 0.0
    return seconds * (SCALE if scale is None else scale)


def sleep(
    seconds: float, real: bool = False, scale: float | None = None
) -> None:
    """Advance the clock; optionally also wait for real."""
    advance(seconds)
    wait = _real_seconds(seconds, real, scale)
    if wait > 0:
        time.sleep(wait)


async def asleep(
    seconds: float, real: bool = False, scale: float | None = None
) -> None:
    """Async twin of `sleep`; always yields to the event loop."""
    advance(seconds)
    # Sleeping 0 still lets other tasks run, as real I/O would.
    await asyncio.sleep(_real_seconds(seconds, real, scale))


class Timer:
    """Virtual (and real) seconds inside a `timer()` block."""

    def __init__(self) -> None:
        self.start = _elapsed
        self.end: float | None = None
        self.real_start = time.perf_counter()
        self.real_end: float | None = None

    @property
    def seconds(self) -> float:
        """Virtual seconds, so far or in total."""
        end = _elapsed if self.end is None else self.end
        return end - self.start

    @property
    def real_seconds(self) -> float:
        """Wall-clock seconds (these vary from run to run)."""
        end = self.real_end or time.perf_counter()
        return end - self.real_start

    def __repr__(self) -> str:
        return f"Timer({self.seconds:.2f} virtual s)"


@contextmanager
def timer(label: str | None = None) -> Iterator[Timer]:
    """Measure virtual time; print it at the end if labeled."""
    t = Timer()
    try:
        yield t
    finally:
        t.end = _elapsed
        t.real_end = time.perf_counter()
        if label is not None:
            print(f"{label}: {t.seconds:.2f} s (virtual)")
