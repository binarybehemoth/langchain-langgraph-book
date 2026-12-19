"""What a conversation costs: counted before, used, priced."""
import larch
from langchain.agents import create_agent
from langchain_core.messages.utils import count_tokens_approximately
from larch import cost, tokens
from larch.cost import PRICES
from larch.models import get_model
from larch.shop.tools import SUPPORT
from larch.sim import SUPPORT_PROMPT

larch.reset()
question = ("Where is my order LL-12006? "
            "sofia.brandt@mailhaven.example")
first = [("system", SUPPORT_PROMPT), ("user", question)]
print("call 1 counted before:",
      tokens.count_messages(first, tools=SUPPORT), "| chars/4:",
      count_tokens_approximately(first, tools=SUPPORT))
agent = create_agent(get_model(), SUPPORT,
                     system_prompt=SUPPORT_PROMPT)
result = agent.invoke({"messages": [("user", question)]})
replies = [m for m in result["messages"] if m.type == "ai"]
print("input tokens per call:",
      [m.usage_metadata["input_tokens"] for m in replies])
total = {k: sum(m.usage_metadata[k] for m in replies)
         for k in ("input_tokens", "output_tokens")}
print("total:", total)
for model_id in ("larch-sim-1", "gpt-6-luna", "claude-opus-5-5"):
    p_in, p_out, read = PRICES[model_id]
    print(f"{model_id:16}{p_in:6.2f} /{p_out:6.2f}  read {read}"
          f"  USD {cost.cost(total, model_id):.4f}")
