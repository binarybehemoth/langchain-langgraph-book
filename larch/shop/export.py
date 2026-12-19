"""Write the handbook and shop data in other formats.

The loading chapter needs messy real-world inputs: five handbook
pages as HTML with site navigation around them, three as PDF
(text PDFs written here in pure Python), the product catalog as
CSV and 50 tickets as JSON. write_files() regenerates them all
in larch/data/files (the employee manual there is hand-written).
"""
from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path

from larch.shop import handbook

FILES_DIR = (Path(__file__).resolve().parent.parent
             / "data" / "files")
HTML_DOCS = ("hb-001", "hb-007", "hb-014", "hb-024", "hb-053")
PDF_DOCS = ("hb-002", "hb-026", "hb-055")


# ---------------------------------------------------------------
# Markdown to HTML (just the subset the handbook uses)
# ---------------------------------------------------------------

def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text


def markdown_to_html(md: str) -> str:
    """Headings, paragraphs, lists, pipe tables, bold, code."""
    out: list[str] = []
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        m = re.match(r"(#{1,6}) (.*)", line)
        if m:
            n = len(m.group(1))
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip()
                         for c in lines[i].strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c)
                           for c in cells):
                    rows.append(cells)
                i += 1
            out.append("<table>")
            for r, cells in enumerate(rows):
                tag = "th" if r == 0 else "td"
                out.append("<tr>" + "".join(
                    f"<{tag}>{_inline(c)}</{tag}>"
                    for c in cells) + "</tr>")
            out.append("</table>")
        elif re.match(r"(\d+\.|-|\*) ", line):
            ordered = line[0].isdigit()
            out.append("<ol>" if ordered else "<ul>")
            while i < len(lines) and re.match(
                    r"(\d+\.|-|\*) ", lines[i]):
                item = re.sub(r"^(\d+\.|-|\*) ", "", lines[i])
                out.append(f"<li>{_inline(item)}</li>")
                i += 1
            out.append("</ol>" if ordered else "</ul>")
        else:
            out.append(f"<p>{_inline(line)}</p>")
            i += 1
    return "\n".join(out)


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title} | Larch &amp; Lantern Help Center</title>
<meta name="description" content="{title} - Larch &amp; Lantern">
<meta name="article:modified_time" content="{updated}">
<link rel="stylesheet" href="/assets/site.4f2a9c.css">
<script src="/assets/analytics.js" async></script>
</head>
<body>
<div class="cookie-banner" id="cookies">We use cookies to keep
your cart and to measure site traffic.
<button>Accept all</button> <button>Settings</button></div>
<header class="site-header">
<a class="logo" href="/">Larch &amp; Lantern</a>
<nav class="main-nav"><ul>
<li><a href="/tents">Tents</a></li>
<li><a href="/packs">Packs</a></li>
<li><a href="/boots">Boots</a></li>
<li><a href="/stoves">Stoves</a></li>
<li><a href="/lights">Lights</a></li>
<li><a href="/apparel">Apparel</a></li>
<li><a href="/clearance">Clearance</a></li>
<li><a href="/help">Help Center</a></li>
</ul></nav>
<form class="search" action="/search"><input name="q"
placeholder="Search gear"><button>Search</button></form>
<a class="cart" href="/cart">Cart (0)</a>
</header>
<nav class="breadcrumb"><a href="/">Home</a> &gt;
<a href="/help">Help Center</a> &gt; {title}</nav>
<main>
<article class="help-article" data-doc="{id}">
{body}
<p class="updated">Last updated {updated}</p>
</article>
<aside class="related"><h2>Related articles</h2><ul>
<li><a href="/help/contact">Contact Us and Support Hours</a></li>
<li><a href="/help/shipping">Shipping Options and Rates</a></li>
<li><a href="/help/returns">Returns and Exchanges Policy</a></li>
</ul>
<div class="promo">Join the Lantern Club: earn points on every
order. <a href="/club">Learn more</a></div></aside>
</main>
<footer class="site-footer">
<form class="newsletter"><label>Get trail tips and new gear
by email</label><input type="email"><button>Sign up</button>
</form>
<ul class="footer-links"><li><a href="/about">About us</a></li>
<li><a href="/help">Help</a></li>
<li><a href="/privacy">Privacy</a></li>
<li><a href="/terms">Terms of use</a></li></ul>
<p class="legal">Larch &amp; Lantern, Quarry Falls, Oregon.
All prices in USD.</p>
</footer>
<script>window.dataLayer = window.dataLayer || [];</script>
</body>
</html>
"""


def write_html(doc: handbook.Doc, folder: Path) -> Path:
    """One handbook page wrapped in the website's clutter."""
    page = PAGE.format(title=html.escape(doc.title), id=doc.id,
                       updated=doc.metadata.get("updated", ""),
                       body=markdown_to_html(doc.text))
    path = folder / f"{doc.id}.html"
    path.write_text(page, "utf-8", newline="\n")
    return path


# ---------------------------------------------------------------
# A minimal text PDF writer (standard Helvetica, no compression)
# ---------------------------------------------------------------

def _pdf_text(s: str) -> str:
    s = s.replace("\\", "\\\\").replace("(", "\\(")
    return s.replace(")", "\\)")


def _wrap(text: str, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}" if line else w
    return lines + ([line] if line else [])


def _pdf_lines(md: str) -> list[tuple[str, int, str]]:
    """(font, size, text) lines from Markdown, wrapped."""
    out: list[tuple[str, int, str]] = []
    for raw in md.split("\n"):
        line = raw.strip()
        if not line:
            out.append(("F1", 10, ""))
            continue
        m = re.match(r"(#{1,6}) (.*)", line)
        if m:
            size = {1: 16, 2: 13}.get(len(m.group(1)), 11)
            out.append(("F2", size, m.group(2)))
            continue
        if line.startswith("|"):
            cells = [c.strip()
                     for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            line = "   ".join(cells)
        line = line.replace("**", "").replace("`", "")
        indent = "    " if re.match(r"(\d+\.|-) ", line) else ""
        for n, part in enumerate(_wrap(line, 92)):
            out.append(("F1", 10, (indent if n else "") + part))
    return out


def write_pdf(doc: handbook.Doc, folder: Path) -> Path:
    """One handbook document as a simple, searchable text PDF."""
    lines = _pdf_lines(doc.text)
    pages: list[list] = [[]]
    y = 740.0
    for font, size, text in lines:
        step = size + 4
        if y - step < 60:
            pages.append([])
            y = 740.0
        y -= step
        pages[-1].append((font, size, y, text))
    objects: list[bytes] = []

    def add(body: str) -> int:
        objects.append(body.encode("latin-1"))
        return len(objects)

    catalog = add("<< /Type /Catalog /Pages 2 0 R >>")
    pages_id = add("")                 # filled in below
    f1 = add("<< /Type /Font /Subtype /Type1 /BaseFont"
             " /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add("<< /Type /Font /Subtype /Type1 /BaseFont"
             " /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    kids = []
    for n, page in enumerate(pages, 1):
        ops = ["BT"]
        for font, size, y, text in page:
            ops.append(f"/{font} {size} Tf 1 0 0 1 72 {y:.1f} Tm"
                       f" ({_pdf_text(text)}) Tj")
        footer = (f"Larch & Lantern - {doc.title} - page {n}"
                  f" of {len(pages)}")
        ops.append(f"/F1 8 Tf 1 0 0 1 72 36 Tm"
                   f" ({_pdf_text(footer)}) Tj")
        ops.append("ET")
        stream = "\n".join(ops)
        content = add(f"<< /Length {len(stream)} >>\nstream\n"
                      f"{stream}\nendstream")
        kids.append(add(
            f"<< /Type /Page /Parent {pages_id} 0 R"
            f" /MediaBox [0 0 612 792] /Contents {content} 0 R"
            f" /Resources << /Font << /F1 {f1} 0 R"
            f" /F2 {f2} 0 R >> >> >>"))
    refs = " ".join(f"{k} 0 R" for k in kids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{refs}] /Count {len(kids)} >>"
    ).encode("latin-1")
    info = add(f"<< /Title ({_pdf_text(doc.title)})"
               f" /Author (Larch & Lantern) >>")
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n".encode()
    data += b"0000000000 65535 f \n"
    for off in offsets:
        data += f"{off:010d} 00000 n \n".encode()
    data += (f"trailer\n<< /Size {len(objects) + 1} /Root"
             f" {catalog} 0 R /Info {info} 0 R >>\n"
             f"startxref\n{xref}\n%%EOF\n").encode()
    path = folder / f"{doc.id}.pdf"
    path.write_bytes(bytes(data))
    return path


# ---------------------------------------------------------------
# Catalog CSV and tickets JSON from a fresh shop
# ---------------------------------------------------------------

def write_products_csv(folder: Path) -> Path:
    """The product catalog with stock, as exported by the shop."""
    from larch import shop
    with shop.open() as s:
        rows = s.query(
            "SELECT p.sku, p.name, p.category, p.brand, p.price,"
            " p.weight_g, p.rating, p.clearance, p.warranty,"
            " i.quantity AS stock, p.description FROM products p"
            " JOIN inventory i USING (sku) ORDER BY p.sku")
    path = folder / "products.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_tickets_json(folder: Path, n: int = 50) -> Path:
    """Every eighth ticket (no gold labels), as a JSON list."""
    from larch import shop
    with shop.open() as s:
        rows = s.query(
            "SELECT ticket_id, created_at, channel, email,"
            " subject, body, priority, status FROM tickets"
            " WHERE category IS NOT NULL ORDER BY ticket_id")
    picked = rows[::max(1, len(rows) // n)][:n]
    path = folder / "tickets.json"
    path.write_text(json.dumps(picked, indent=2) + "\n", "utf-8",
                    newline="\n")
    return path


def write_files(folder: Path = FILES_DIR) -> list[Path]:
    """Regenerate every exported file in folder."""
    folder.mkdir(parents=True, exist_ok=True)
    docs = {d.id: d for d in handbook.load()}
    paths = [write_html(docs[i], folder) for i in HTML_DOCS]
    paths += [write_pdf(docs[i], folder) for i in PDF_DOCS]
    paths.append(write_products_csv(folder))
    paths.append(write_tickets_json(folder))
    return paths


if __name__ == "__main__":
    for p in write_files():
        print(p.name)
