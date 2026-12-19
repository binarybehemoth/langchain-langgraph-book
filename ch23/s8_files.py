"""File search and a shell, given a temporary folder (23.8)."""
import os
import sys
import tempfile
from pathlib import Path

import larch
from langchain.agents.middleware import (
    FilesystemFileSearchMiddleware, ShellToolMiddleware)
from larch.models import call, scripted

from ch21.support_agent import build_agent

BASH = ["C:/Program Files/Git/bin/bash.exe"] \
    if sys.platform == "win32" else ["/bin/bash"]
os.environ["CARRIER_KEY"] = "sk-test-123"   # a secret of this app
larch.reset()
with tempfile.TemporaryDirectory() as root:   # never your files
    Path(root, "returns.md").write_text("Window: 30 days.\n")
    Path(root, ".env").write_text("CARRIER_KEY=sk-test-123\n")
    glob, grep = FilesystemFileSearchMiddleware(
        root_path=root, use_ripgrep=False).tools
    print(glob.invoke({"pattern": "*.md"}), "|",
          glob.invoke({"pattern": "../*"}), "|",
          grep.invoke({"pattern": "KEY",
                       "output_mode": "content"}))
    shell = ShellToolMiddleware(workspace_root=root,
                                shell_command=BASH)
    model = scripted(call("shell", command="cd / && pwd; "
                          "echo KEY=[$CARRIER_KEY]"), "Done.")
    out = build_agent(model, middleware=[shell]).invoke(
        {"messages": [("user", "Look around.")]})
    print(" | ".join(out["messages"][2].text.splitlines()))
