"""Context editing rewrites the request, not the state."""
import larch
from langchain.agents.middleware import (
    ClearToolUsesEdit, ContextEditingMiddleware)
from larch.models import call, scripted

from ch21.support_agent import build_agent

ASK = {"messages": [("user", "Compare LL-10423, LL-10187 and "
                     "LL-10652. maya.ortiz@fernmail.example")]}
LOOKUPS = [call("get_order", order_id=o)
           for o in ("LL-10423", "LL-10187", "LL-10652")]
CLEAR = ContextEditingMiddleware(
    edits=[ClearToolUsesEdit(trigger=500, keep=1)])

for middleware in ([], [CLEAR]):
    larch.reset()
    model = scripted(*LOOKUPS, "LL-10423 is the largest.")
    out = build_agent(model, middleware=middleware).invoke(ASK)
    seen = [m.text[:9] for m in model.last_turn.messages
            if m.type == "tool"]
    tokens = model.last_turn.input_tokens
    print(f"{tokens:,} tokens, model saw", seen)
kept = [len(m.text) for m in out["messages"] if m.type == "tool"]
print("the state keeps", kept, "characters")
