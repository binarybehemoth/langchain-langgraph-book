"""Numbers behind the figure of 43.1: tokens at each border, S2.

Prints the input and output tokens of every model call in order
(supervisor, three calls of the money desk, supervisor), the size
of the request that went down, of the answer that came back, and
of the desk's whole transcript. The SVG in 43-01 is drawn by hand
from these numbers.
"""
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import get_buffer_string

import larch
from larch import tokens

from ch43.team import ASK, build, specialist


class Calls(BaseCallbackHandler):
    """Input and output tokens of every model call, in order."""
    def __init__(self):
        self.rows = []

    def on_llm_end(self, response, **kwargs):
        usage = response.generations[0][0].message.usage_metadata
        self.rows.append((usage["input_tokens"],
                          usage["output_tokens"]))

if __name__ == "__main__":
    larch.reset()
    calls = Calls()
    out = build().invoke({"messages": [("user", ASK["S2"])]},
                         {"callbacks": [calls]})
    said = out["messages"]
    down = said[1].tool_calls[0]["args"]["request"]
    print("request down:", tokens.count(down))
    print("answer back:", tokens.count(said[2].text))
    for k, (tin, tout) in enumerate(calls.rows, 1):
        print(f"  model call {k}: in {tin}, out {tout}")
    larch.reset()
    inner = specialist("money").invoke(
        {"messages": [("user", ASK["S2"])]})["messages"]
    text = get_buffer_string(inner)
    print("desk transcript:", tokens.count(text))
