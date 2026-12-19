"""Before a release: which nodes do waiting threads stand at?"""
from collections import Counter


def in_use(graph, saver) -> Counter:
    """Count, per node name, the threads that wait there."""
    threads = {item.config["configurable"]["thread_id"]
               for item in list(saver.list(None))}   # read first
    names = Counter()
    for thread in sorted(threads):
        config = {"configurable": {"thread_id": thread}}
        names.update(graph.get_state(config).next)
    return names


def stranded(waiting: Counter, new_graph) -> dict:
    """The names in `waiting` that `new_graph` no longer has."""
    nodes = set(new_graph.get_graph().nodes)
    return {name: n for name, n in waiting.items()
            if name not in nodes}
