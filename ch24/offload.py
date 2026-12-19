"""Offload large tool results to files (24.5.3)."""
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware
from langchain.messages import ToolMessage
from langchain.tools import tool
from larch import tokens

__all__ = ["Offload"]


class Offload(AgentMiddleware):
    """Move tool results above `limit` tokens into files."""

    def __init__(self, folder: Path | str, limit: int = 400):
        super().__init__()
        self.folder, self.limit = Path(folder), limit

        @tool
        def read_result(ref: str, query: str) -> str:
            """Return the records of a stored result that
            contain the query (an id, a name or a word)."""
            path = self.folder / f"{ref}.txt"
            if not path.exists():
                return f"not_found: no stored result {ref}"
            lines = path.read_text("utf-8").splitlines()
            hits = [x for x in lines
                    if query.lower() in x.lower()]
            return "\n".join(hits[:5]) or "no record matches"
        self.tools = [read_result]       # create_agent adds it

    def wrap_tool_call(self, request, handler):
        msg = handler(request)
        if not isinstance(msg, ToolMessage) or (
                msg.name == "read_result"
                or tokens.count(msg.text) <= self.limit):
            return msg
        ref = f"r{len(list(self.folder.iterdir())) + 1}"
        records = msg.text.replace("}, {", "}\n{")   # one a line
        (self.folder / f"{ref}.txt").write_text(records, "utf-8")
        head = " ".join(msg.text.split()[:12])
        return msg.model_copy(update={"content": (
            f"[{tokens.count(msg.text)} tokens stored as {ref}; "
            f"read_result(ref, query) searches it] {head} ...")})
