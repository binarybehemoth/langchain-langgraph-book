"""The quarter's report: a plain agent and a deep agent."""
from deepagents import create_deep_agent
from langchain_core.exceptions import ContextOverflowError

import larch
from larch.cost import Budget
from larch.models import scripted
from larch.shop.tools import make_tools

from ch21.support_agent import PROMPT, build_agent
from ch45.report import ASK, SIZES, clerk

def plain(model):                        # the agent of 21.2
    return build_agent(model, tools=make_tools())   # 13 tools

def deep(model):                         # the same, made deep
    return create_deep_agent(model, make_tools(),
                             system_prompt=PROMPT)

for name, build in (("plain", plain), ("deep", deep)):
    larch.reset()
    SIZES.clear()
    model = scripted(clerk, loop=True, context_window=16_000)
    bill = Budget()                      # counts calls and tokens
    try:
        out = build(model).invoke({"messages": [("user", ASK)]},
                                  {"callbacks": [bill]})
        end = out["messages"][-1].text
    except ContextOverflowError as e:
        end = f"{type(e).__name__}: {str(e)[7:].split(';')[0]}"
    print(f"{name:5} {bill.calls:3} calls {bill.input_tokens:9,}"
          f" tokens in, largest call {max(SIZES):,}")
    print(f"      {end}")
