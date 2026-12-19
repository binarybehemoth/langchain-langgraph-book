"""Is every installed package past its last advisory?"""
from importlib.metadata import version

from packaging.version import Version

FIXED = {           # package: first fixed version, December 19
    "langchain-core": "1.3.3", "langchain": "1.3.9",
    "langgraph": "1.2.14", "langgraph-checkpoint": "4.4.1",
    "langgraph-checkpoint-sqlite": "3.1.2",
    "langgraph-checkpoint-postgres": "3.1.3",
    "langgraph-sdk": "0.4.6", "langgraph-api": "0.15.0",
    "langgraph-cli": "0.4.32", "langsmith": "0.8.18",
    "deepagents": "0.7.25",
}
late = 0
for name, fixed in FIXED.items():
    have = version(name)                   # installed metadata
    ok = Version(have) >= Version(fixed)
    late += not ok
    print(f"{name:30} {have:8} needs {fixed:7}"
          f" {'ok' if ok else 'UPGRADE'}")
print("packages to upgrade:", late)
raise SystemExit(1 if late else 0)         # fail the build
