"""Run the tests of one file, or of this folder, with pytest."""
import subprocess
import sys
from pathlib import Path


def check(file=None, *args):
    """Run pytest in a child process, print its report and exit
    with its code; without a file, run every test here."""
    path = Path(file or __file__).resolve()
    names = [path.name] if file else []
    done = subprocess.run(
        [sys.executable, "-m", "pytest", *args, *names],
        cwd=path.parent, capture_output=True, text=True)
    print(done.stdout.rstrip() or done.stderr.rstrip())
    raise SystemExit(done.returncode)


if __name__ == "__main__":
    check()
