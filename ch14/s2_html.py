"""Front matter of a Markdown file, and the article of a page."""
from pathlib import Path

import larch
import yaml
from bs4 import BeautifulSoup
from langchain_core.documents import Document

DATA = Path(larch.__file__).parent / "data"
raw = next(DATA.glob("handbook/hb-001-*.md")).read_text("utf-8")
_, front, text = raw.split("---\n", 2)
for loader in (yaml.SafeLoader, yaml.BaseLoader):
    meta = yaml.load(front, Loader=loader)
    print(loader.__name__, [meta["updated"], meta["version"]])
md = Document(text, metadata=meta, id=meta["id"])

html = (DATA / "files" / "hb-007.html").read_text("utf-8")
soup = BeautifulSoup(html, "html.parser")
page = soup.get_text("\n", strip=True)
print("page:", len(page), "chars |", page.splitlines()[1])
main = soup.find("main")
for tag in main.find_all(["aside", "nav", "form", "script"]):
    tag.decompose()                     # remove page furniture
stamp = main.find(class_="updated").extract().get_text()
doc = Document(main.get_text("\n", strip=True), metadata={
    "title": soup.title.string.split(" | ")[0],
    "updated": stamp.removeprefix("Last updated ")})
print("main:", len(doc.page_content), "chars |",
      *doc.metadata.values())
