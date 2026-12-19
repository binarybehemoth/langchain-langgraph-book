"""The report's rules, tested without any model."""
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

from deepagents.backends.utils import create_file_data

from ch64.scout.notes import Note, notes_in, path_for
from ch64.scout.report import assemble, check, sections

ASK = "What does a return cost?"
PLAN = [ASK, "Do you match prices?"]
NOTE = Note(ASK, "USD 6.95 is deducted. [hb-001]", ["hb-001"])
FILES = {path_for(ASK): create_file_data(NOTE.text())}


def test_a_note_survives_the_file():
    assert notes_in(FILES) == {ASK: NOTE}


def test_the_report_follows_the_plan():
    report = assemble("Returns", PLAN, FILES)
    assert list(sections(report)) == [ASK]
    assert "- Do you match prices? (not researched)" in report
    assert "[hb-001] Returns and Exchanges Policy" in report
    assert check(report, PLAN, FILES) == []


def test_a_changed_number_is_found():
    report = assemble("Returns", PLAN, FILES)
    found = check(report.replace("6.95", "9.65"), PLAN, FILES)
    assert found == ["What does a return cost?...:"
                     " 9.65 is in no cited source"]


def test_a_dropped_question_is_found():
    report = assemble("Returns", PLAN[:1], FILES)
    assert check(report, PLAN, FILES) == [
        "missing: Do you match prices?"]
