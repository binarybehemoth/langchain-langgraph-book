"""An image and a PDF as standard blocks, and what two providers'
classes would send for them. Nothing is sent: the request bodies are
built with the private _get_request_payload and inspected."""
import base64
import pathlib
import struct
import zlib

import larch
from langchain.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI


def tiny_png():
    """A valid 1 x 1 PNG (69 bytes), standing in for a photo."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"\x00\x8b\x5a\x2b")
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", pixels) + chunk(b"IEND", b""))


def paths(d, prefix=""):
    """The key paths of a nested dict, without its values."""
    for k, v in d.items():
        if isinstance(v, dict):
            yield from paths(v, prefix + k + ".")
        elif k != "type" or prefix:
            yield prefix + k


b64 = lambda data: base64.b64encode(data).decode()
files = pathlib.Path(larch.__file__).parent / "data" / "files"
pdf = files / "hb-002.pdf"
question = HumanMessage(content=[
    {"type": "text", "text": "Is the stove in my photo damaged?"},
    {"type": "image", "base64": b64(tiny_png()),
     "mime_type": "image/png"},
    {"type": "file", "base64": b64(pdf.read_bytes()),
     "mime_type": "application/pdf", "filename": "hb-002.pdf"}])
for llm in (ChatOpenAI(model="gpt-6-luna", api_key="placeholder",
                       use_responses_api=False),
            ChatAnthropic(model="claude-opus-5-5",
                          api_key="placeholder")):
    p = llm.profile
    print(type(llm).__name__, "image_inputs:", p["image_inputs"],
          "pdf_inputs:", p["pdf_inputs"])
    body = llm._get_request_payload([question])
    for part in body["messages"][0]["content"][1:]:
        print(f"  {part['type']:10}", list(paths(part)))
