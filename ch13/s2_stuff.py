import larch
from langchain_core.exceptions import ContextOverflowError
from larch import cost, tokens
from larch.models import get_model
from larch.shop import handbook
from larch.show import show

larch.reset()
QUESTION = "How many days do I have to return an item?"
RULE = ("Answer only from the context and cite the source ids. "
        "If you do not know, say so. Answer in one sentence.")
whole = "\n\n".join(f"[{d.id}] {d.title}\n{d.text}"
                    for d in handbook.load())       # all 60
print("handbook:", tokens.count(whole), "tokens")
messages = [("system", RULE + "\nContext:\n" + whole),
            ("human", QUESTION)]
try:
    get_model("sim", seed=0).invoke(messages)      # 32,000 window
except ContextOverflowError as e:
    show(f"{type(e).__name__}: {e}")

reply = get_model("sim-strong", seed=0).invoke(messages)
show(reply)
usd = cost.cost(reply, "claude-opus-5-5")         # list prices
print(f"claude-opus-5-5: USD {usd:.4f} for "
      f"{reply.usage_metadata['input_tokens']} tokens in")
