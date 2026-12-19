"""What the installed family demands of itself."""
from importlib.metadata import requires, version

from packaging.requirements import Requirement

FAMILY = {"langchain", "langchain-core", "langgraph", "langsmith",
          "langgraph-prebuilt", "langgraph-checkpoint",
          "langgraph-sdk"}
for name in ("langchain", "langgraph", "deepagents"):
    print(name, version(name), "needs")
    for need in map(Requirement, requires(name)):
        if need.name in FAMILY and need.marker is None:
            print(f"    {need.name} {need.specifier}")
