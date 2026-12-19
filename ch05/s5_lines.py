"""The numbers of the comparison table in 5.5: lines of code of
each build (blank and comment lines not counted), model calls and
tokens of the graph build (the other two print their own)."""
from pathlib import Path

import larch

from ch05.s1_task import QUESTION
from ch05.s4_graph import builder, model

HERE = Path(__file__).parent
for name in ("s2_by_hand.py", "s3_agent.py", "s4_graph.py",
             "s4_memory.py", "s4_pause.py"):
    lines = (HERE / name).read_text().splitlines()
    code = [ln for ln in lines
            if ln.strip() and not ln.strip().startswith("#")]
    print(f"{name:14} {len(code):3} lines")

larch.reset()
result = builder.compile().invoke({"messages": [("user", QUESTION)]})
used = sum(m.usage_metadata["total_tokens"]
           for m in result["messages"] if m.type == "ai")
print("s4_graph.py: model calls", model.bound.calls, "tokens", used)
