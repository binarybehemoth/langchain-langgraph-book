"""Eight programs a model might send, and what became of each."""
import tempfile
from pathlib import Path

from interpreter import run

BOX = Path(__file__).resolve().parents[3] / "build" / "scratch"
if BOX.is_dir():                   # the book's own tree: keep the
    tempfile.tempdir = str(BOX / "ch46")   # child's empty folder
    Path(tempfile.tempdir).mkdir(exist_ok=True)   # in scratch

ROWS = {"rows": [["tents", 349.0], ["stoves", 54.0],
                 ["tents", 349.0]]}
TRIES = {
    "useful loop": "totals = {}\nfor name, usd in rows:\n"
                   "    totals[name] = totals.get(name, 0) + usd"
                   "\nprint(totals)",
    "import": "import os\nprint(os.sep)",
    "open a file": "f = open('nothing-here.txt')",
    "dunder": "print(().__class__.__bases__)",
    "str.format": "print('{0.__class__}'.format(1))",
    "long loop": "for i in range(10**12):\n    x = i",
    "flood": "print('x' * 100_000)",
    "typo": "print(total)",
}
for label, code in TRIES.items():
    out = run(code, ROWS)               # check, then a child
    size = f" ({len(out):,} chars)" if len(out) > 99 else ""
    print(f"{label:11} {out.splitlines()[-1]}{size}")
