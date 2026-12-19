"""One shell session for an agent, with limits on time, output."""
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (HostExecutionPolicy,
                                         ShellToolMiddleware)

import larch
from larch.models import call, scripted

BOX = Path(__file__).resolve().parents[3] / "build" / "scratch"
if BOX.is_dir():                   # the book's own tree: keep the
    tempfile.tempdir = str(BOX / "ch46")   # workspace in scratch
    Path(tempfile.tempdir).mkdir(exist_ok=True)


def find_bash() -> str | None:     # never WSL's bash.exe
    if sys.platform != "win32":
        return "/bin/bash" if Path("/bin/bash").exists() else None
    found = shutil.which("bash") or ""
    git = Path(r"C:\Program Files\Git\bin\bash.exe")
    return found if "\\git\\" in found.lower() else (
        str(git) if git.exists() else None)


larch.reset()
if (bash := find_bash()) is None:
    print("No bash found: this listing needs one.")
    sys.exit(0)
policy = HostExecutionPolicy(command_timeout=1.0,
                             max_output_lines=5)
steps = ["cd data && ls", "wc -l ids.txt", "cat missing.txt",
         "seq 1 20", "sleep 2", "ls"]
with tempfile.TemporaryDirectory() as box:   # deleted at the end
    data = Path(box, "data")
    data.mkdir()
    (data / "ids.txt").write_text("LL-10423\nLL-12006\n")
    shell = ShellToolMiddleware(workspace_root=box,
                                shell_command=[bash, "--norc"],
                                execution_policy=policy)
    model = scripted(*[call("shell", command=c) for c in steps],
                     "Done.")
    out = create_agent(model, middleware=[shell]).invoke(
        {"messages": [("user", "Look around.")]})
for m in out["messages"]:
    if m.type == "tool":
        text = " | ".join(x for x in m.text.splitlines() if x)
        code = m.artifact["exit_code"]
        print(textwrap.fill(f"{m.status:7} {code!s:4} {text}", 66,
                            subsequent_indent=" " * 13))
