"""A PDF loader of our own: BaseLoader plus pypdf."""
import re
from collections.abc import Iterator
from pathlib import Path

import larch
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PdfReader

FILES = Path(larch.__file__).parent / "data" / "files"


class PdfLoader(BaseLoader):
    footer = re.compile(r".+ - page \d+ of \d+")    # page footer

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def lazy_load(self) -> Iterator[Document]:
        reader = PdfReader(self.path)
        for n, page in enumerate(reader.pages, start=1):
            lines = [line for line in
                     page.extract_text().splitlines()
                     if not self.footer.fullmatch(line)]
            yield Document("\n".join(lines), metadata={
                "source": self.path.name, "page": n,
                "pages": len(reader.pages),
                "title": reader.metadata.title})


if __name__ == "__main__":
    for p in PdfLoader(FILES / "hb-002.pdf").load():
        print(*p.metadata.values(), len(p.page_content), "chars")
        print(repr(p.page_content[70:110]))
