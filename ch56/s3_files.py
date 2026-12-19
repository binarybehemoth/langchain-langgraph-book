"""Check langgraph.json and write a Dockerfile, without Docker."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from ch56.server_ctl import clean_environment

PROJECT = Path(__file__).parent / "server"


def langgraph(folder: Path, *args: str) -> str:
    done = subprocess.run(        # no usage report, no keys
        [sys.executable, "-m", "langgraph_cli", *args], cwd=folder,
        env=clean_environment(), capture_output=True,
        encoding="utf-8", check=True)         # exit code 0
    path = str(folder.resolve() / "langgraph.json")
    text = done.stdout.replace(path, "langgraph.json")
    return text.replace("—", "-").strip()    # ASCII


print(langgraph(PROJECT, "validate"))
with tempfile.TemporaryDirectory() as temp:
    typo = json.loads((PROJECT / "langgraph.json").read_text())
    typo["checkpoint"] = {"ttl": {"default_ttl": 60}}
    (Path(temp) / "langgraph.json").write_text(json.dumps(typo))
    print(langgraph(Path(temp), "validate").splitlines()[-1])
    langgraph(PROJECT, "dockerfile", f"{temp}/Dockerfile")
    for line in Path(temp, "Dockerfile").read_text().splitlines():
        if line.startswith(("FROM", "COPY", "ENV")):
            print(line if len(line) < 67 else line[:62] + " ...")
