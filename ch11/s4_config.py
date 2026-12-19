"""Tags and metadata travel down a chain; run_name does not."""
import larch
from langchain_core.runnables import (RunnableConfig,
                                      RunnableLambda)
from larch.models import echo

larch.reset()


def peek(d: dict, config: RunnableConfig) -> str:   # any step
    print(config["tags"], config.get("run_name"),
          config.get("max_concurrency"))
    print(config["metadata"])
    return d["ticket"]


triage = (RunnableLambda(peek) | echo()).with_config(
    tags=["triage"], metadata={"queue": "delivery"},
    run_name="triage", max_concurrency=4)
call = {"tags": ["nightly"], "metadata": {"ticket_id": "T-10340"}}
print(triage.invoke({"ticket": "Where is LL-12006?"}, call).text)
