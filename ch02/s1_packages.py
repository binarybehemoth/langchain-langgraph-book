"""The packages of the stack: versions, and which needs which."""
import textwrap
from importlib import metadata

from packaging.requirements import Requirement

STACK = ["langchain-core", "langchain", "langgraph",
         "langgraph-prebuilt", "langgraph-checkpoint",
         "langgraph-sdk", "langchain-openai", "langsmith",
         "deepagents", "langchain-text-splitters",
         "langchain-classic", "langchain-community"]
cells = [f"{d:24}{metadata.version(d):>7}" for d in STACK]
for left, right in zip(cells[::2], cells[1::2]):
    print(left, "  ", right)


def wrap(label, names):
    print(textwrap.fill(f"{label}: {', '.join(names)}", 66,
          subsequent_indent="    ", break_on_hyphens=False))


for dist in ("langchain", "langgraph", "langchain-core"):
    reqs = [Requirement(r) for r in metadata.requires(dist)]
    shown = [str(r) if dist == "langchain" else r.name
             for r in reqs if not r.marker]
    wrap(f"{dist} needs", shown)
