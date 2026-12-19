"""A scanned page has no text layer: a model that sees it."""
import base64
import io

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_core.documents import Document
from larch.models import get_model
from larch.shop import handbook
from PIL import Image, ImageDraw
from pypdf import PdfReader


def make_scan() -> bytes:
    """hb-001 drawn as pixels on a letter page, saved as a PDF."""
    page = Image.new("L", (850, 1100), 255)        # 100 dpi
    draw = ImageDraw.Draw(page)
    for i, line in enumerate(handbook.get("hb-001").text
                             .splitlines()[:40]):
        draw.text((60, 60 + 24 * i), line[:110], fill=0)
    out = io.BytesIO()
    page.save(out, "PDF")
    return out.getvalue()


def page_request(png: bytes) -> HumanMessage:
    return HumanMessage(content_blocks=[
        {"type": "text", "text": "Transcribe it as Markdown."},
        {"type": "image", "mime_type": "image/png",
         "base64": base64.b64encode(png).decode()}])


def transcribe(model, png: bytes, source: str, page: int):
    if not (model.profile or {}).get("image_inputs"):
        return None                   # this model cannot see
    reply = model.invoke([page_request(png)])
    return Document(reply.text, metadata={"source": source,
                                          "page": page})


page = PdfReader(io.BytesIO(make_scan())).pages[0]
print("text layer:", len(page.extract_text()), "characters")
png = io.BytesIO()
page.images[0].image.save(png, "PNG")         # the page as pixels
print("page image:", f"{len(png.getvalue()):,} bytes PNG")
model = get_model()           # LARCH_MODEL may name one that sees
doc = transcribe(model, png.getvalue(), "scan.pdf", page=1)
print(model.profile["name"], "->", doc)
for spec in ("anthropic:claude-haiku-5-5", "openai:gpt-6-luna",
             "google_genai:gemini-4-hydrogen"):
    p = init_chat_model(spec, api_key="placeholder").profile
    print(f"{spec:31} images {p['image_inputs']}, "
          f"PDF {p['pdf_inputs']}")
