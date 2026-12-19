"""The prefix two customers' requests share, in two layouts."""
from pathlib import Path

from larch import tokens

RULES = (Path(__file__).parent
         / "prompts/shop_assistant.txt").read_text("utf-8")
WHO = "Today is 2026-12-01. The customer is {}."
ASKED = [("Maya Ortiz", "Did LL-10423 arrive?"),      # 09:00
         ("Sofia Brandt", "Where is LL-12006?")]      # 09:02


def request(layout: str, name: str, question: str) -> list[str]:
    who = WHO.format(name)               # the volatile line
    system = (f"{who}\n{RULES}" if layout == "top"
              else f"{RULES}\n{who}")
    return tokens.pieces(f"{system}\n{question}")


for layout in ("top", "bottom"):
    a, b = (request(layout, *asked) for asked in ASKED)
    same = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    print(f"{layout:7} shared prefix {same:4} of {len(b)} tokens")
