"""The check's rules, one test each, without a model."""
from langchain_core.documents import Document

from ch62.docqa.cite import cited, problems


def chunk(doc_id: str, text: str) -> Document:
    return Document(text, metadata={"doc_id": doc_id})


SHOWN = [chunk("hb-006", "Refunds take 5 business days."),
         chunk("hb-007", "Shipping is free above USD 75.00.")]


def test_a_backed_answer_passes():
    text = "It takes 5 business days. [hb-006]"
    assert problems(text, SHOWN) == []
    assert cited(text + " [hb-006]") == ["hb-006"]


def test_no_citation_or_an_unseen_source():
    assert problems("5 days.", SHOWN)[0] == "no source is cited"
    assert problems("Yes. [hb-999]", SHOWN) == [
        "hb-999 was not in the context"]


def test_a_number_from_another_source():
    text = "Free above USD 75.00. [hb-006]"
    assert problems(text, SHOWN) == [
        "75.00 is in no cited source"]


def test_a_source_with_two_chunks():
    shown = [chunk("hb-001", "Returns: 30 days from delivery."),
             chunk("hb-001", "Return shipping costs USD 6.95.")]
    text = "30 days; USD 6.95 for the label. [hb-001]"
    assert problems(text, shown) == []
