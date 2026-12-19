"""One task on four backends: where did the files go?"""
import tempfile
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import (CompositeBackend,
                                 FilesystemBackend,
                                 StateBackend, StoreBackend)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

import larch
from larch.models import call, scripted

SCRATCH = Path(__file__).parents[3] / "build" / "scratch" / "ch45"
SCRATCH.mkdir(parents=True, exist_ok=True)

WRITE = [call("write_file", file_path="/drafts/q4.md",
              content="38"),
         call("write_file", file_path="/memories/style.md",
              content="One line per order.")]
READ = call("read_file", file_path="/memories/style.md")

def run(backend, folder):
    """Thread t1 writes two files; thread t2 reads one back."""
    store = InMemoryStore()
    agent = create_deep_agent(
        scripted(WRITE, READ, "Done.", READ, "Done."),
        backend=backend, store=store,
        checkpointer=InMemorySaver())
    for thread in ("t1", "t2"):
        cfg = {"configurable": {"thread_id": thread}}
        out = agent.invoke({"messages": [("user", "Go.")]}, cfg)
    t1 = agent.get_state({"configurable": {"thread_id": "t1"}})
    found = sorted(item.key for item in store.search(("shop",)))
    keys = " ".join(found)   # sorted: two parallel writes, any order
    t2 = "not found" not in out["messages"][-2].text
    files = len(t1.values.get("files", {}))
    return files, len(list(folder.rglob("*.md"))), t2, keys

memories = StoreBackend(namespace=lambda runtime: ("shop",))
with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
    disk = Path(tmp)                     # deleted at the end
    backends = {"state": StateBackend(),
                "disk": FilesystemBackend(root_dir=disk),
                "store": memories,
                "composite": CompositeBackend(
                    default=StateBackend(),
                    routes={"/memories/": memories})}
    print("backend   ckpt disk  t2     store keys")
    for name, backend in backends.items():
        larch.reset()
        n, on_disk, t2, keys = run(backend, disk)
        print(f"{name:9} {n:4} {on_disk:4}  {t2!s:5}  {keys}")
        for f in disk.rglob("*.md"):     # empty the folder again
            f.unlink()
