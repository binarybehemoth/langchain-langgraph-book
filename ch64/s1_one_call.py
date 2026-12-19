"""Five questions in one call to the answering graph of 62."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import larch
from larch.models import get_model

from ch62.docqa import graph
from ch62.docqa.evaluate import grade
from ch64.scout.briefs import ASKED, WEEK

larch.reset()
qa = graph.build(get_model())             # the steady assistant
out = qa.invoke({"question": " ".join(WEEK.plan)})
print(out["answer"])
print("sources shown:", sorted({d.metadata["doc_id"]
                                for d in out["documents"]}))
print(*(f"{i} {grade(ASKED[i], out)}" for i in WEEK.ids),
      sep="\n")
