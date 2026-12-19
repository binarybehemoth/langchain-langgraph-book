"""What the support agent sends on its last call of S2."""
import larch
from larch import tokens
from larch.models import get_model

from ch21.support_agent import build_agent

larch.reset()
model = get_model()                     # the steady assistant
build_agent(model).invoke({"messages": [(
    "user", "The stove in my order LL-10423 arrived broken. "
            "Refund please. maya.ortiz@fernmail.example")]})
turn = model.last_turn                  # what the model received
parts = {"system": 0, "human": 0, "ai": 0, "tool": 0,
         "tool schemas": tokens.count_tools(turn.tools)}
for m in turn.messages:                 # by message type
    parts[m.type] += tokens.count_message(m)
total = sum(parts.values())
for part, n in parts.items():
    print(f"{part:14}{n:7,}{n / total:6.0%}")
print(f"call {turn.call:<9}{total:7,}  (usage "
      f"{turn.input_tokens:,})")
