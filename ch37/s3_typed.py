"""Typed answers: the schema of Approval checks the answer."""
import json

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import is_invalid_resume
from langgraph.types import Command
from larch import shop
from pydantic import ValidationError

from ch36.refund_flow import S3, build

larch.reset()
graph = build(checkpointer=InMemorySaver())        # 36.3
config = {"configurable": {"thread_id": "LL-10877"}}
asked = graph.invoke(S3, config, version="v2").interrupts[0]
print("form:", asked.response_schema["required"])
for answer in (True, {"approved": "maybe"}):
    try:
        graph.invoke(Command(resume=answer), config)
    except ValidationError as e:
        print(f"{answer!r}: {e.error_count()} error(s),",
              e.errors()[0]["type"], is_invalid_resume(e))
snap = graph.get_state(config)
print("waits:", snap.next, snap.interrupts[0].id == asked.id,
      "| error kept:", snap.tasks[0].error is not None)
body = '{"approved": true, "reviewer": "ST-03", "note": "photo"}'
out = graph.invoke(Command(resume=json.loads(body)), config)
paid = shop.default().ledger("LL-10877")[0]
print(out["decision"], paid["amount"], paid["approved_by"])
