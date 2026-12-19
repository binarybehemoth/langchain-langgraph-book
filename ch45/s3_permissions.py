"""Rules on the file tools: allow, ask a person, deny."""
from deepagents import FilesystemPermission as Rule
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import larch
from larch.models import call, scripted

W, R = ["write"], ["read"]
RULES = [Rule(operations=W, paths=["/reports/**"]),
         Rule(operations=W, paths=["/refunds/**"],
              mode="interrupt"),
         Rule(operations=W, paths=["/**"], mode="deny"),
         Rule(operations=R, paths=["/staff/**"], mode="deny")]
def write(path):
    return call("write_file", file_path=path, content="LL-10423")

larch.reset()
model = scripted(
    [write("/reports/q4.md"), write("/handbook/hb-001.md"),
     call("read_file", file_path="/staff/pay.md")],
    write("/refunds/batch.csv"), "Done.")
agent = create_deep_agent(model, permissions=RULES,
                          checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "rules"}}
out = agent.invoke({"messages": [("user", "File it.")]}, cfg)
for m in out["messages"][2:5]:
    print(f"{m.status:7} {m.text[:57]}")
asked = out["__interrupt__"][0].value["action_requests"][0]
print("waiting:", asked["name"], asked["args"]["file_path"])
out = agent.invoke(Command(resume={"decisions": [
    {"type": "approve"}]}), cfg)
print("files:", list(out["files"]), "|", out["messages"][-1].text)
