"""Load pages over HTTP, from a server on this machine."""
import http.server
import threading
from functools import partial
from pathlib import Path

import httpx
import larch
from bs4 import BeautifulSoup
from langchain_core.documents import Document

FILES = Path(larch.__file__).parent / "data" / "files"
handler = partial(http.server.SimpleHTTPRequestHandler,
                  directory=FILES)
server = http.server.ThreadingHTTPServer(("127.0.0.1", 21140),
                                         handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
BASE = "http://127.0.0.1:21140/"


def load_page(url: str) -> Document:
    r = httpx.get(url, timeout=5,
                  headers={"User-Agent": "ll-kb/1.0"})
    r.raise_for_status()                    # 404 -> an error
    soup = BeautifulSoup(r.text, "html.parser")
    text = soup.find("main").get_text("\n", strip=True)
    return Document(text, metadata={"source": url})


try:
    page = load_page(BASE + "hb-007.html")
    print(len(page.page_content), "chars")
    load_page(BASE + "hb-099.html")
except httpx.HTTPStatusError as e:
    print(type(e).__name__, e.response.status_code)
finally:
    server.shutdown()          # stop serve_forever
    server.server_close()      # release the port
