"""larch: the companion package of "LangChain and LangGraph".

It simulates Larch & Lantern, an invented online shop for
outdoor gear: a virtual clock, a token counter, chat models
driven by Python policies (scripted or simulated), price
tables, small local embedding models, page-width printers,
and (in `larch.shop`) the shop's database, services, tools and
handbook. Nothing here needs a network or an API key.

    import larch
    larch.reset()          # a fresh world for every listing
"""

from __future__ import annotations

import importlib
import importlib.util

__version__ = "1.0.0"


def reset() -> None:
    """Start a fresh world: clock, counters and default shop."""
    from larch import clock, models

    clock.reset()
    models.reset_counters()
    if importlib.util.find_spec("larch.shop") is None:
        return  # the shop package is not there (yet)
    shop = importlib.import_module("larch.shop")
    fresh = getattr(shop, "_reset_default", None)
    if callable(fresh):
        fresh()
