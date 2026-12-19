"""A research note: one question, its answer, what was read."""
import hashlib
from dataclasses import dataclass


@dataclass
class Note:
    question: str
    answer: str
    read: list[str]               # source ids, in reading order
    status: str = "answered"      # or "open"

    def text(self) -> str:
        return (f"# {self.question}\nstatus: {self.status}\n"
                f"read: {' '.join(self.read)}\n\n{self.answer}\n")

    @classmethod
    def parse(cls, text: str) -> "Note":
        head, _, answer = text.partition("\n\n")
        title, status, read = head.split("\n")
        return cls(title[2:], answer.strip(),
                   read.split()[1:], status.split()[1])


def path_for(question: str) -> str:
    """Where the note on a question lives: same question, same
    file, whoever writes it and in whatever order."""
    name = hashlib.sha1(question.encode()).hexdigest()[:8]
    return f"/notes/{name}.md"


def notes_in(files: dict) -> dict[str, "Note"]:
    """The notes of a file state, by question."""
    notes = [Note.parse(record["content"])
             for path, record in sorted(files.items())
             if path.startswith("/notes/")]
    return {note.question: note for note in notes}
