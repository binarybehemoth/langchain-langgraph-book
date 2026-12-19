from typing import Annotated

from typing_extensions import TypedDict

import larch
from ch32.s1_collision import fan_out
from larch import shop


def merge(left: dict, right: dict) -> dict:
    return {**left, **right}            # a new dict; right wins

def keep_max(left: float, right: float) -> float:
    print(f"  keep_max({left}, {right})")
    return max(left, right)

class Review(TypedDict, total=False):
    facts: Annotated[dict, merge]
    risk: Annotated[float, keep_max]

larch.reset()
order = shop.get_order("LL-10877")      # Jonah Whitley's tent

def check_amount(state: Review) -> dict:
    over = order["items"][0]["line_total"] > 100.00
    return {"facts": {"needs_approval": over}, "risk": 0.6 * over}

def check_window(state: Review) -> dict:
    days = order["days_since_delivery"]
    return {"facts": {"days": days}, "risk": 0.9 * (days > 30)}

print(fan_out(Review, check_window, check_amount).invoke({}))
