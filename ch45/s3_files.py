"""The file tools, called by the scripted model."""
from deepagents import create_deep_agent

import larch
from larch.models import call, scripted

NOTE = "LL-10423 stove USD 54.00\nLL-10877 tent: needs approval\n"
model = scripted(
    call("write_file", file_path="/notes/q4.md", content=NOTE),
    call("edit_file", file_path="/notes/q4.md",
         old_string="needs approval", new_string="supervisor"),
    call("read_file", file_path="/notes/q4.md", offset=1),
    call("grep", pattern="USD", output_mode="content"),
    call("read_file", file_path="/notes/old.md"), "Done.")
larch.reset()
out = create_deep_agent(model).invoke(
    {"messages": [("user", "Keep notes on the refunds.")]})
for m in out["messages"][2::2]:          # the tool results
    print(f"{m.name:10} {m.text.replace(chr(10), ' | ')[:54]}")
print("state:", list(out["files"]), "|",
      *out["files"]["/notes/q4.md"])
