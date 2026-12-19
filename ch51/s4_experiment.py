import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"  # a real model's stay
OFF = KEYS + "^OTEL_|^LANG(SMITH|CHAIN)_(?!ENDPOINT$)"
for name in list(os.environ):  # 1. no key, no tracing setting
    if re.search(OFF, name):
        del os.environ[name]
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"
LOCAL = "http://127.0.0.1:"
for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
    if not os.environ.get(name, "").startswith(LOCAL):
        os.environ[name] = LOCAL + "9"         # 2. discard port

import uuid

from langsmith import Client, evaluate, tracing_context
from langsmith.schemas import Example

from ch51.policy import correct, dataset, right_source, target

answer = target()                   # k = 4, seed 0


def untraced(inputs: dict) -> dict:
    with tracing_context(enabled=False):        # 3. no runs out
        return answer(inputs)


examples = [Example(id=uuid.uuid4(), inputs=e["inputs"],
                    outputs=e["outputs"], metadata=e["metadata"])
            for e in dataset()]
local = Client(api_key="none", auto_batch_tracing=False)   # 4.
results = evaluate(
    untraced, data=examples, evaluators=[correct, right_source],
    client=local, upload_results=False)                      # 5.
graded = [r for row in results
          for r in row["evaluation_results"]["results"]
          if r.score is not None]           # None: not graded
for key in ("correct", "right_source"):
    mine = [r.score for r in graded if r.key == key]
    print(f"{key}: {sum(mine) / len(mine):.3f} of {len(mine)}")
