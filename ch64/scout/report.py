"""The report: assembled from the notes, then checked."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from langchain_core.documents import Document

from ch62.docqa.cite import cited, problems
from ch64.scout.notes import notes_in
from larch.shop import handbook

OPEN = "## Open questions"


def assemble(title: str, plan: list[str], files: dict) -> str:
    """Sections in the order of the plan; gaps are named."""
    notes, body, gaps, used = notes_in(files), [], [], []
    for question in plan:
        note = notes.get(question)
        if note is None or note.status == "open":
            why = "not researched" if note is None \
                else "the sources read do not say"
            gaps.append(f"- {question} ({why})")
            continue
        body.append(f"## {question}\n{note.answer}")
        used += [i for i in cited(note.answer) if i not in used]
    listed = [f"- [{i}] {handbook.get(i).title}, updated"
              f" {handbook.get(i).metadata['updated']}"
              for i in used]
    return "\n\n".join([f"# {title}", *body, OPEN,
                        "\n".join(gaps) or "- none",
                        "## Sources", "\n".join(listed)]) + "\n"


def sections(report: str) -> dict[str, str]:
    """The answered questions of a report, with their text."""
    head = report.partition(OPEN)[0]
    return dict(re.findall(r"^## (.+)\n((?:(?!## ).*\n?)*)",
                           head, re.M))


def check(report: str, plan: list[str], files: dict) -> list[str]:
    """What is wrong with the report as it stands (maybe [])."""
    notes, found = notes_in(files), []
    answered, gaps = sections(report), report.partition(OPEN)[2]
    for question in plan:
        if question not in answered and question not in gaps:
            found.append(f"missing: {question}")
    for question, text in answered.items():
        read = notes[question].read if question in notes else []
        sources = [Document(handbook.get(i).text,
                            metadata={"doc_id": i}) for i in read]
        found += [f"{question[:30]}...: {p}"
                  for p in problems(text, sources, question)]
    return found
