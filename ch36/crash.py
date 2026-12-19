"""Kill a child process at a chosen point (Chapters 36, 45, 53, 57).

crash_at(script, *args) runs `python script args...` in a new
process, waits for the line the child prints when it reaches
the point (it starts with "at "), kills the process and returns
that line. The child must wait after printing it, so that the
kill, not the child, decides when it ends.
"""
import subprocess
import sys
import threading
from pathlib import Path


def crash_at(script: str | Path, *args: object,
             marker: str = "at ", timeout: float = 60.0) -> str:
    """Start the child, wait for its marker line, kill it."""
    child = subprocess.Popen(
        [sys.executable, str(script), *map(str, args)],
        stdout=subprocess.PIPE, text=True)
    watchdog = threading.Timer(timeout, child.kill)
    watchdog.start()
    try:
        for line in child.stdout:
            if line.startswith(marker):
                return line.strip()       # the child waits here
        raise RuntimeError(f"{Path(script).name} ended without"
                           f" a line starting with {marker!r}")
    finally:
        watchdog.cancel()
        child.kill()                      # our own child only
        child.communicate()               # read the pipe to EOF
