"""Deep agent file tools stay in the root; execute does not."""
import sys
import tempfile
import textwrap
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend

import larch
from larch.models import call, scripted

BOX = Path(__file__).resolve().parents[3] / "build" / "scratch"
if BOX.is_dir():                   # the book's own tree: keep the
    tempfile.tempdir = str(BOX / "ch46")   # folders in scratch
    Path(tempfile.tempdir).mkdir(exist_ok=True)

larch.reset()
peek = ("type ..\\above.txt" if sys.platform == "win32"
        else "cat ../above.txt")       # cmd.exe or /bin/sh
with tempfile.TemporaryDirectory() as box:   # deleted at the end
    Path(box, "above.txt").write_text("one level above the root")
    root = Path(box, "root")
    root.mkdir()
    model = scripted(call("read_file", file_path="/../above.txt"),
                     call("execute", command=peek), "Done.")
    shell = LocalShellBackend(root_dir=root, timeout=5)
    agent = create_deep_agent(model, backend=shell)
    out = agent.invoke({"messages": [("user", "Read it.")]})
for m in out["messages"]:
    if m.type == "tool":
        text = " | ".join(x for x in m.text.splitlines() if x)
        print(textwrap.fill(f"{m.name:9} {m.status:7} {text}", 66,
                            subsequent_indent=" " * 18))
