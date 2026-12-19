"""A simple, documented token counter.

Real tokenizers differ from model to model. This one follows a
rule you can apply by hand, and lands close to real counts for
English text (about 1.3 tokens per word):

- a word of up to 6 letters is 1 token; a longer word is one
  token per 4 letters, rounded up ("conversation" = 3);
- a number is one token per 3 digits, rounded up ("10423" = 2);
- every other visible character is 1 token ("$", "-", "?");
- spaces and line breaks are free.

A message costs 4 tokens of overhead plus its content; tool
calls count as their name and JSON arguments; bound tools count
as their JSON schemas.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    convert_to_messages,
)
from langchain_core.utils.function_calling import (
    convert_to_openai_tool,
)

MESSAGE_OVERHEAD = 4
IMAGE_TOKENS = 85  # a low-detail image, as many providers bill it

_PIECE = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")


def _size(word: str) -> int:
    if word[0].isdigit():
        return math.ceil(len(word) / 3)
    if word[0].isascii() and word[0].isalpha():
        return 1 if len(word) <= 6 else math.ceil(len(word) / 4)
    return 1


def pieces(text: str) -> list[str]:
    """Split text into the pieces that `count` counts."""
    out: list[str] = []
    for match in _PIECE.finditer(text):
        word = match.group()
        n = _size(word)
        if n == 1:
            out.append(word)
        else:
            step = 3 if word[0].isdigit() else 4
            out.extend(word[i:i + step]
                       for i in range(0, len(word), step))
    return out


def count(text: str) -> int:
    """Return the number of tokens in `text`."""
    if not text:
        return 0
    return sum(_size(m.group()) for m in _PIECE.finditer(text))


def content_text(content: Any) -> str:
    """Return the countable text of message content."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            kind = block.get("type")
            if kind == "text":
                parts.append(str(block.get("text", "")))
            elif kind == "reasoning":
                parts.append(str(block.get("reasoning", "")))
            elif kind in ("image", "image_url"):
                continue  # counted separately
            else:
                parts.append(json.dumps(block, sort_keys=True))
    return "\n".join(parts)


def _images(content: Any) -> int:
    if isinstance(content, str):
        return 0
    return sum(
        1 for b in content or []
        if isinstance(b, dict)
        and b.get("type") in ("image", "image_url")
    )


def count_message(message: BaseMessage) -> int:
    """Tokens of one message, overhead included."""
    n = MESSAGE_OVERHEAD + count(content_text(message.content))
    n += IMAGE_TOKENS * _images(message.content)
    if isinstance(message, AIMessage):
        for call in message.tool_calls:
            n += count(call["name"])
            n += count(json.dumps(call["args"], sort_keys=True))
    return n


def _as_messages(messages: Any) -> list[BaseMessage]:
    if isinstance(messages, (str, BaseMessage)):
        messages = [messages]
    return convert_to_messages(list(messages))


def tool_schema(tool: Any) -> dict[str, Any]:
    """Return a tool in OpenAI format (dicts pass through)."""
    if isinstance(tool, dict) and "function" in tool:
        return tool
    return convert_to_openai_tool(tool)


def count_tools(tools: Iterable[Any]) -> int:
    """Tokens of bound tool schemas, counted as JSON."""
    return sum(
        count(json.dumps(tool_schema(t), sort_keys=True))
        for t in tools
    )


def count_messages(
    messages: Any, tools: Sequence[Any] | None = None
) -> int:
    """Tokens of a conversation plus its bound tools."""
    total = sum(count_message(m) for m in _as_messages(messages))
    return total + count_tools(tools or [])
