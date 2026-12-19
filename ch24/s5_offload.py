"""A large tool result goes to a file; the model reads it back."""
import tempfile
from textwrap import shorten
from pathlib import Path

import larch
from larch import tokens
from larch.models import call, scripted

from ch21.support_agent import build_agent
from ch24.offload import Offload

larch.reset()
model = scripted(
    call("list_orders", email="maya.ortiz@fernmail.example"),
    call("read_result", ref="r1", query="Spark 2"),
    "It was order LL-10423.")
with tempfile.TemporaryDirectory() as folder:
    agent = build_agent(model, middleware=[Offload(Path(folder))])
    out = agent.invoke({"messages": [("user", "Which order had "
        "my Spark 2 stove? maya.ortiz@fernmail.example")]})
for m in out["messages"][2::2]:                  # the two results
    print(f"{m.name:12}{tokens.count_message(m):4} tokens:",
          shorten(m.text, 40))
