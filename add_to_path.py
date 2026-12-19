"""Put this folder on the import path of the active environment.

Run it once, with the virtual environment of 3.1.2 active:

    python add_to_path.py          (with uv: uv run python add_to_path.py)

It writes a one-line path file into the environment's site-packages,
so that `import larch` and `from ch14.split import ...` work from
every folder, and also in the child processes and local servers that
some listings start. To undo it, delete the file it names.
"""
import sys
import sysconfig
from pathlib import Path

if sys.prefix == sys.base_prefix:
    sys.exit("No virtual environment is active: activate the one "
             "of 3.1.2 first, so that no system Python is changed.")
root = Path(__file__).resolve().parent
# the environment's own site-packages on every system (on Debian and
# Ubuntu, site.getsitepackages() names folders that do not exist)
target = Path(sysconfig.get_path("purelib")) / "larch_book.pth"
target.write_text(str(root) + "\n", encoding="utf-8")
print("wrote", target)
print("on the import path:", root)
