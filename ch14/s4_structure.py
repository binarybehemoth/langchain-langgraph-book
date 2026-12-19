"""Splitting by structure: headings first, then length."""
from pathlib import Path

import larch
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter)

FILES = Path(larch.__file__).parent / "data" / "files"
manual = (FILES / "employee_manual.md").read_text("utf-8")
levels = [("#" * n, f"h{n}") for n in range(1, 5)]  # h1 to h4
sections = MarkdownHeaderTextSplitter(levels).split_text(manual)
print(len(sections), "sections, metadata keys",
      list(sections[10].metadata))
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=0).split_documents(sections)
print(len(chunks), "chunks of at most 600 characters")
orphan = next(c for c in chunks if c.page_content.startswith("|")
              and "---" not in c.page_content)
print(orphan.metadata["h3"], "|", orphan.page_content[:33])
