"""Plan, execute, update, read back from the saved checkpoints."""
from collections import Counter

from langgraph.checkpoint.memory import InMemorySaver

from s3_channels import build

saver = InMemorySaver()
graph = build().compile(checkpointer=saver)
config = {"configurable": {"thread_id": "41.4"}}
graph.invoke({}, config)

def short(name: str) -> str:
    return name.replace("branch:to:", "to:")

def due(cp: dict) -> list[str]:
    """The plan: a full trigger newer than the node has seen."""
    full, ver = cp["channel_values"], cp["channel_versions"]
    return [name for name, node in graph.nodes.items()
            if any(t in full and ver[t] > cp["versions_seen"]
                   .get(name, {}).get(t, "")
                   for t in node.triggers)]

rows = list(saver.list(config))[::-1]           # oldest first
print("step  plan       writes             new versions")
for before, after in zip(rows, rows[1:]):
    plan = due(before.checkpoint)
    assert plan == list(graph.get_state(before.config).next)
    n = Counter(short(c) for _, c, _ in before.pending_writes)
    wrote = [c + (f"({n[c]})" if n[c] > 1 else "")
             for c in sorted(n)]
    old = before.checkpoint["channel_versions"]
    new = [f"{short(c)}={int(v.split('.')[0])}" for c, v in
           sorted(after.checkpoint["channel_versions"].items())
           if old.get(c) != v]
    print(f"{after.metadata['step']:>4}  {' '.join(plan):10} "
          f"{' '.join(wrote):18} {' '.join(new)}")
