import re
from importlib.metadata import requires

from packaging.markers import Marker

NO_EXTRAS = {"extra": ""}           # count required packages only


def dependencies(root):
    """Every package that installing `root` brings along."""
    seen, todo = set(), [root]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for req in requires(name) or []:
            spec, _, marker = req.partition(";")
            if marker and not Marker(marker).evaluate(NO_EXTRAS):
                continue            # optional, or not this OS
            dep = re.split(r"[ <>=!~\[(]", spec.strip())[0]
            todo.append(re.sub(r"[-_.]+", "-", dep).lower())
    return seen - {root}


for name in ("openai", "anthropic", "langchain", "langgraph"):
    print(f"{name:10} brings {len(dependencies(name))} packages")
