"""What each installed package says about its license."""
from importlib.metadata import distribution

NAMES = ("langchain langgraph deepagents langgraph-cli langgraph-sdk "
         "langgraph-api langgraph-runtime-inmem")

for name in NAMES.split():
    info = distribution(name).metadata
    terms = info.get("License-Expression") or info.get("License")
    print(f"{name:24} {info['Version']:8} {terms}")
text = distribution("langgraph-api").read_text("licenses/LICENSE")
limits = [ln for ln in text.splitlines() if ln.startswith("You may not")]
print(f"langgraph-api's LICENSE: {text.splitlines()[0]},",
      len(limits), "limitations")
