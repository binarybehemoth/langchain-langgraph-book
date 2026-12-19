"""Each warning of the old bot as a work order."""
import re
import textwrap
import warnings
from pathlib import Path

from larch import shop
from larch.models import scripted
from ch61 import old_bot

PARTS = {"what": r"`?([\w.]+)`? (?:was|has)",
         "since": r"[Dd]eprecated in (.+?) (?:and|to)",
         "until": r"removed in (V?[\d.]*\d)",
         "instead": r"((?:Use|See) .*?|`from .*?`)(?: instead)?"
                    r"(?:\. |\.?$)"}

with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    old_bot.polite(scripted("Sorry for the delay."), "ur parcel")
    old_bot.chat(scripted("Hello Maya."))("Hi, I am Maya.")
    old_bot.agent(scripted(), shop.open())
for w in seen:
    part = {name: re.search(pattern, str(w.message))[1]
            for name, pattern in PARTS.items()}
    where = f"{Path(w.filename).name}:{w.lineno}"
    print(f"{part['what']} ({where}) since {part['since']}")
    todo = f"until {part['until']}: {part['instead']}"
    print("  " + textwrap.shorten(todo, 64, placeholder=" ..."))
