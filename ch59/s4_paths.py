"""A tool that reads the agent's notes, and the name "../"."""
import shutil
import tempfile
from pathlib import Path

# a temporary folder of its own, removed at the end
BOOK = Path(__file__).resolve().parents[3]
WORK = BOOK / "build" / "scratch" / "ch59"
if not WORK.parent.is_dir():
    WORK = Path(tempfile.gettempdir())
WORK.mkdir(parents=True, exist_ok=True)
home = Path(tempfile.mkdtemp(dir=WORK))
(home / "notes").mkdir()
(home / "notes" / "todo.txt").write_text("call the carrier")
(home / "payroll.txt").write_text("not for the agent")
ROOT = home / "notes"


def read_note(name: str) -> str:
    """Read one of the agent's notes (first version)."""
    return (ROOT / name).read_text()


def read_note_checked(name: str) -> str:
    """The same, after resolving where the name leads."""
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        return "refused: outside the notes folder"
    return path.read_text()


try:
    for name in ("todo.txt", "../payroll.txt"):
        print(f"{name:15} first:   {read_note(name)!r}")
        print(f"{'':15} checked: {read_note_checked(name)!r}")
finally:
    shutil.rmtree(home)
