"""A prompt kept in a file, saved as JSON, versioned by a hash."""
import hashlib
import json
from pathlib import Path

from langchain_core.load import dumpd, load
from langchain_core.prompts import ChatPromptTemplate


def version(prompt: ChatPromptTemplate) -> str:
    """12 hex digits of a hash of the prompt's JSON form."""
    blob = json.dumps(dumpd(prompt), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


HERE = Path(__file__).parent     # the prompt is beside this file
text = (HERE / "prompts/shop_assistant.txt").read_text("utf-8")
prompt, edited = (ChatPromptTemplate.from_messages(
    [("system", system), ("human", "{question}")]) for system in
    (text, text.replace("3 sentences", "2 sentences")))
data = dumpd(prompt)                    # dicts and lists: JSON
print(data["id"], load(data, allowed_objects="core") == prompt)
print("version", version(prompt), "->", version(edited))
