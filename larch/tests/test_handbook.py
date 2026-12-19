"""Tests of the handbook and of the files in other formats."""
from __future__ import annotations

import csv
import difflib
import json
import re
from itertools import combinations

import pytest
import yaml

from larch.shop import db, export, handbook

DOCS = handbook.load()
BY_ID = {d.id: d for d in DOCS}
CATALOG = {p["sku"]: p for p in db.read_catalog()}
CATEGORIES = {"returns", "shipping", "warranty", "products",
              "care", "account", "loyalty", "privacy",
              "support-internal", "safety"}
KEYS = ["id", "title", "category", "audience", "owner", "updated",
        "version", "status"]


def text(doc_id: str) -> str:
    return BY_ID[doc_id].text


def test_sixty_documents_with_front_matter():
    assert [d.id for d in DOCS] == [f"hb-{n:03d}"
                                    for n in range(1, 61)]
    for d in DOCS:
        assert list(d.metadata)[:8] == KEYS, d.id
        assert d.metadata["category"] in CATEGORIES
        assert d.metadata["audience"] in ("public", "internal")
        assert d.metadata["status"] in ("current", "superseded")
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}",
                            d.metadata["updated"])
        assert d.metadata["updated"] <= "2026-11-30"
        assert d.text.startswith(f"# {d.title}\n")
        raw = d.path.read_text("utf-8")
        front = yaml.safe_load(raw.split("---\n")[1])
        assert front["id"] == d.id     # also valid YAML
    assert {d.metadata["category"] for d in DOCS} == CATEGORIES


def test_lengths():
    for d in DOCS:
        assert 250 <= d.words <= 900, (d.id, d.words)
    total = sum(d.words for d in DOCS)
    assert 28_000 <= total <= 37_000


def test_files_are_plain_ascii():
    for d in DOCS:
        raw = d.path.read_bytes()
        assert raw.isascii() and b"\r" not in raw, d.id
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert "{" not in d.text and "}" not in d.text
        assert not re.search(r"\$\d", d.text)   # money as USD


def test_skus_names_and_prices_match_the_database():
    for d in DOCS:
        for sku in set(re.findall(r"\b[A-Z]{3}-\d{4}\b", d.text)):
            assert sku in CATALOG, (d.id, sku)
            assert CATALOG[sku]["name"] in d.text, (d.id, sku)
        # "Name (SKU), USD x" or "(SKU) at/for USD x"
        for sku, price in re.findall(
                r"\(([A-Z]{3}-\d{4})\)(?:,| at| for| costs)"
                r" USD (\d+\.\d\d)", d.text):
            assert float(price) == CATALOG[sku]["price"], (
                d.id, sku)
        for line in d.text.split("\n"):
            skus = set(re.findall(r"\b[A-Z]{3}-\d{4}\b", line))
            if line.startswith("|") and len(skus) == 1:
                sku = skus.pop()
                money = re.findall(r"USD (\d+\.\d\d)", line)
                if money:
                    assert float(money[0]) == (
                        CATALOG[sku]["price"]), (d.id, line)


def test_cross_references_exist():
    refs = 0
    for d in DOCS:
        for ref in re.findall(r"\bhb-\d{3}\b", d.text):
            assert ref in BY_ID, (d.id, ref)
            refs += ref != d.id
    assert refs >= 60


def test_binding_facts_of_section_1():
    facts = {
        "hb-001": ["30 days", "USD 6.95", "45 days",
                   "5 business days", "final sale"],
        "hb-007": ["USD 5.95", "USD 75.00", "USD 14.95",
                   "USD 19.95", "3 to 6 business days",
                   "1 to 2 business days"],
        "hb-008": ["USD 19.95", "USD 27.95", "USD 32.95",
                   "USD 8.00", "7 to 14 business days"],
        "hb-014": ["2 years", "1 year", "lifetime"],
        "hb-042": ["USD 100.00", "USD 500.00", "Lena Marsh",
                   "Tomasz Wilk", "Aisha Benn", "Rhea Dalton",
                   "Victor Ames"],
        "hb-043": ["last four digits", "order id"],
        "hb-053": ["500 points", "USD 10.00"],
        "hb-037": ["TB3-26A", "LGT-5101"],
        "hb-057": ["08:00", "20:00", "09:00", "17:00"],
    }
    for doc_id, phrases in facts.items():
        for phrase in phrases:
            assert phrase.lower() in text(doc_id).lower(), (
                doc_id, phrase)
    assert re.search(r"no restocking fee", text("hb-001"), re.I)


def test_the_superseded_policy():
    v1 = BY_ID["hb-002"]
    assert v1.metadata["status"] == "superseded"
    assert v1.metadata["superseded_by"] == "hb-001"
    assert [d.id for d in DOCS
            if d.metadata["status"] != "current"] == ["hb-002"]
    for old in ["14 days", "10 business days", "USD 8.95",
                "store credit", "restocking fee"]:
        assert old in v1.text, old
    for new in ["30 days", "5 business days", "USD 6.95",
                "final sale", "45 days"]:
        assert new not in v1.text, new
    for d in DOCS:
        if d.id != "hb-002":
            assert "USD 8.95" not in d.text, d.id


def test_the_contradicting_memo():
    memo = BY_ID["hb-011"]
    assert memo.metadata["audience"] == "internal"
    assert memo.metadata["status"] == "current"   # not fixed
    assert "USD 50.00" in memo.text
    assert "USD 75.00" not in memo.text
    free = re.compile(r"free (standard )?shipping[^.]{0,60}"
                      r"USD 50\.00", re.I)
    assert [d.id for d in DOCS if free.search(d.text)] == [
        "hb-011"]


def test_the_near_duplicate_pair():
    def ratio(a, b):
        return difflib.SequenceMatcher(
            None, text(a), text(b), autojunk=False).ratio()
    pair = ratio("hb-022", "hb-023")
    assert pair > 0.75
    assert BY_ID["hb-022"].title != BY_ID["hb-023"].title
    others = [ratio(a.id, b.id) for a, b in combinations(
        [d for d in DOCS if d.metadata["category"] == "care"], 2)
        if {a.id, b.id} != {"hb-022", "hb-023"}]
    assert pair > max(others) + 0.3


def test_bm25_search():
    hits = handbook.search("return window days unused packaging")
    assert hits[0]["id"] in ("hb-001", "hb-002", "hb-020")
    # The teaching defects win keyword searches on purpose.
    assert handbook.search("restocking fee")[0]["id"] == "hb-002"
    ids = [h["id"] for h in handbook.search("return policy", k=3)]
    assert "hb-001" in ids and "hb-002" in ids
    assert handbook.search("is shipping free")[0]["id"] == (
        "hb-011")
    assert handbook.search("STV-3310")[0]["id"] in {
        d.id for d in DOCS if "STV-3310" in d.text}
    assert handbook.search("zzzz qqqq") == []
    assert len(handbook.search("tent", k=3)) == 3
    assert handbook.tokenize("Returns of STV-3310 cost USD 6.95"
                             ) == ["return", "stv-3310", "cost",
                                   "usd", "6.95"]


def test_langchain_documents_and_sections():
    docs = handbook.as_documents()
    assert len(docs) == 60 and docs[0].id == "hb-001"
    assert docs[0].metadata["source"].startswith("handbook/")
    assert len(handbook.as_documents(audience="public")) == 45
    assert len(handbook.as_documents(current_only=True)) == 59
    parts = handbook.sections()
    assert len(parts) > 200
    assert len({p["id"] for p in parts}) == len(parts)
    assert handbook.get("hb-042").title == (
        "Refund Authority and Approvals")
    with pytest.raises(KeyError):
        handbook.get("hb-999")


# -- other formats (section 4.5) ---------------------------------

FILES = export.FILES_DIR


def test_html_pages_contain_the_document_and_clutter():
    pages = sorted(FILES.glob("*.html"))
    assert [p.stem for p in pages] == list(export.HTML_DOCS)
    for p in pages:
        page = p.read_text("utf-8")
        assert page.isascii()
        assert "<nav class=\"main-nav\">" in page
        assert "cookie-banner" in page and "<footer" in page
        doc = BY_ID[p.stem]
        assert f"<h1>{doc.title}</h1>" in page.replace(
            "&amp;", "&")
        plain = re.sub(r"<[^>]+>", "", page)
        plain = plain.replace("&amp;", "&").replace("&#x27;", "'")
        sentence = next(line for line in doc.text.split("\n")
                        if len(line) > 80 and line[0].isalpha())
        assert sentence[:60] in plain


def test_pdfs_are_valid_text_pdfs():
    pdfs = sorted(FILES.glob("*.pdf"))
    assert [p.stem for p in pdfs] == list(export.PDF_DOCS)
    for p in pdfs:
        data = p.read_bytes()
        assert data.startswith(b"%PDF-1.4") and data.rstrip(
            ).endswith(b"%%EOF")
        start = int(re.search(rb"startxref\n(\d+)",
                              data).group(1))
        assert data[start:start + 4] == b"xref"
        offsets = re.findall(rb"(\d{10}) 00000 n", data)
        for n, off in enumerate(offsets, 1):
            assert data[int(off):].startswith(b"%d 0 obj" % n)
        shown = b" ".join(re.findall(rb"\((.*?)\) Tj", data))
        shown = shown.replace(b"\\(", b"(").replace(b"\\)", b")")
        words = BY_ID[p.stem].text.split()[2:40]
        assert " ".join(words)[:40].encode() in b" ".join(
            shown.split())


def test_products_csv_and_tickets_json():
    with (FILES / "products.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 150
    assert {r["sku"] for r in rows} == set(CATALOG)
    assert all(float(r["price"]) == CATALOG[r["sku"]]["price"]
               for r in rows)
    tickets = json.loads((FILES / "tickets.json").read_text())
    assert len(tickets) == 50
    assert len({t["ticket_id"] for t in tickets}) == 50
    assert all("category" not in t for t in tickets)


def test_employee_manual_is_long_and_deep():
    manual = (FILES / "employee_manual.md").read_text("utf-8")
    assert manual.isascii()
    assert 5_500 <= len(manual.split()) <= 7_000
    levels = re.findall(r"(?m)^(#{1,6}) ", manual)
    counts = {n: sum(len(h) == n for h in levels)
              for n in range(1, 6)}
    assert counts[1] == 1 and counts[2] >= 8
    assert counts[3] >= 20 and counts[4] >= 10 and counts[5] >= 1


def test_exports_are_up_to_date(tmp_path):
    export.write_files(tmp_path)
    for p in tmp_path.iterdir():
        assert p.read_bytes() == (FILES / p.name).read_bytes(), (
            p.name)
