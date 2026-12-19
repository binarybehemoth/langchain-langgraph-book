"""The upgrade gate: the tests plain, then deprecations as errors."""
import os
import subprocess
import sys
from pathlib import Path

SECRET = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def clean_env(bot: str) -> dict:
    """No tracing variables and nothing named like a secret."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LANGSMITH_", "LANGCHAIN_"))
           and not any(word in k.upper() for word in SECRET)}
    return {**env, "BOT": bot}


LC = "langchain_core._api.LangChainDeprecationWarning"
LG = "langgraph.warnings.LangGraphDeprecationWarning"
STRICT = ["-W", f"error::{LC}", "-W", f"error::{LG}"]


def run_tests(bot: str, strict: bool = False) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header",
         "-p", "no:cacheprovider", "test_bot.py",
         *(STRICT if strict else [])],
        cwd=Path(__file__).parent, env=clean_env(bot),
        capture_output=True, text=True)
    report = (done.stdout or done.stderr).strip()
    return report.splitlines()[-1].rsplit(" in ", 1)[0]  # no time


if __name__ == "__main__":
    for bot in ("ch61.old_bot", "ch61.new_bot"):
        for strict in (False, True):
            mode = "strict" if strict else "plain"
            print(f"{bot:13} {mode:6} {run_tests(bot, strict)}")
