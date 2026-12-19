"""The Chat Completions wire format, both ways.

Requests arrive as JSON dicts. `check_chat` refuses what a
provider would refuse (HTTP 400), `to_messages` turns the wire
messages into LangChain messages, and `make_reply` turns the
model's AIMessage back into what goes on the wire: one JSON body
(`completion_body`) or a list of stream chunks (`stream_chunks`).
"""

from __future__ import annotations

import base64
import calendar
import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from larch import clock, tokens

ROLES = ("system", "developer", "user", "assistant", "tool")
FORMATS = ("text", "json_object", "json_schema")
FINGERPRINT = "fp_larch_wire_1"
EPOCH = calendar.timegm(clock.START.timetuple())  # world start
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class WireError(Exception):
    """A request the server refuses, with its HTTP status."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        kind: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.kind = kind
        self.code = code
        self.param = param
        self.headers = dict(headers or {})

    def body(self) -> dict[str, Any]:
        """The error in the provider's JSON shape."""
        return {"error": {
            "message": self.message, "type": self.kind,
            "param": self.param, "code": self.code}}


def bad(message: str, param: str | None = None) -> WireError:
    """A 400 Bad Request error."""
    return WireError(400, message, param=param)


# ---------------------------------------------------------------
# Checking a request
# ---------------------------------------------------------------


def check_chat(body: Any) -> None:
    """Raise WireError(400) for a request an API would refuse."""
    if not isinstance(body, dict):
        raise bad("the request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise bad("missing required parameter: 'model'", "model")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise bad("'messages' must be a non-empty array",
                  "messages")
    _check_messages(msgs)
    names = _check_tools(body.get("tools"))
    _check_choice(body.get("tool_choice"), names)
    _check_format(body.get("response_format"))
    for key in ("max_tokens", "max_completion_tokens"):
        v = body.get(key)
        if v is not None and (type(v) is not int or v < 1):
            raise bad(f"'{key}' must be a positive integer", key)
    if body.get("n", 1) not in (1, None):
        raise bad("this server returns one choice: 'n' must be 1",
                  "n")
    stop = body.get("stop")
    if stop is not None and not isinstance(stop, str) and not (
            isinstance(stop, list) and len(stop) <= 4
            and all(isinstance(s, str) for s in stop)):
        raise bad("'stop' must be a string or up to 4 strings",
                  "stop")


def _check_messages(msgs: list[Any]) -> None:
    waiting: list[str] = []  # tool call ids still unanswered
    for i, m in enumerate(msgs):
        where = f"messages[{i}]"
        if not isinstance(m, dict):
            raise bad(f"{where} must be an object", where)
        role = m.get("role")
        if role not in ROLES:
            raise bad(f"{where}: unknown role {role!r}",
                      f"{where}.role")
        if role != "tool" and waiting:
            raise bad(
                "an assistant message with 'tool_calls' must be "
                "followed by a tool message for each call; no "
                f"answer for: {', '.join(waiting)}", where)
        content = m.get("content")
        if content is None and role != "assistant":
            raise bad(f"{where}: 'content' is required",
                      f"{where}.content")
        if content is not None and not isinstance(
                content, (str, list)):
            raise bad(f"{where}: 'content' must be a string or "
                      "an array of parts", f"{where}.content")
        if role == "assistant":
            for j, call in enumerate(m.get("tool_calls") or []):
                waiting.append(_check_call(call, f"{where}"
                                           f".tool_calls[{j}]"))
        elif role == "tool":
            call_id = m.get("tool_call_id")
            if call_id not in waiting:
                raise bad(
                    f"{where}: a tool message must answer a tool "
                    "call of the assistant message before it; "
                    f"tool_call_id {call_id!r} is not one",
                    f"{where}.tool_call_id")
            waiting.remove(call_id)
    if waiting:
        raise bad("the last assistant message has tool calls "
                  f"without answers: {', '.join(waiting)}",
                  "messages")


def _check_call(call: Any, where: str) -> str:
    fn = call.get("function") if isinstance(call, dict) else None
    if not (isinstance(fn, dict)
            and isinstance(call.get("id"), str)
            and isinstance(fn.get("name"), str)
            and isinstance(fn.get("arguments"), str)):
        raise bad(f"{where} needs 'id', 'function.name' and "
                  "'function.arguments' (a JSON string)", where)
    return call["id"]


def _check_tools(tools: Any) -> list[str]:
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise bad("'tools' must be an array", "tools")
    names = []
    for i, t in enumerate(tools):
        fn = t.get("function") if isinstance(t, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if t.get("type") != "function" or not isinstance(
                name, str) or not _NAME.match(name):
            raise bad(
                f"tools[{i}] must be {{'type': 'function', "
                "'function': {'name': ...}}} with a name of "
                "letters, digits, '_' or '-'", f"tools[{i}]")
        names.append(name)
    return names


def _check_choice(choice: Any, names: list[str]) -> None:
    if choice is None or choice in ("auto", "none"):
        return
    if choice == "required":
        if not names:
            raise bad("tool_choice 'required' needs tools",
                      "tool_choice")
        return
    fn = (choice.get("function") if isinstance(choice, dict)
          else None)
    name = fn.get("name") if isinstance(fn, dict) else None
    if name not in names:
        raise bad(f"tool_choice names no tool of the request: "
                  f"{choice!r}", "tool_choice")


def _check_format(fmt: Any) -> None:
    if fmt is None:
        return
    kind = fmt.get("type") if isinstance(fmt, dict) else None
    if kind not in FORMATS:
        raise bad("response_format.type must be one of "
                  f"{', '.join(FORMATS)}", "response_format")
    if kind == "json_schema":
        spec = fmt.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(
                spec.get("name"), str):
            raise bad("response_format.json_schema needs a "
                      "'name'",
                      "response_format")


# ---------------------------------------------------------------
# Wire messages -> LangChain messages
# ---------------------------------------------------------------


def _content(content: Any) -> Any:
    """Wire content as LangChain content (text parts joined)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = [p for p in content if isinstance(p, dict)]
    if all(p.get("type") == "text" for p in parts):
        return "\n".join(str(p.get("text", "")) for p in parts)
    return parts  # text and images: keep the parts


def _lc_call(call: dict[str, Any]) -> dict[str, Any]:
    fn = call["function"]
    try:
        args = json.loads(fn["arguments"] or "{}")
    except ValueError:
        args = None
    if not isinstance(args, dict):
        return {"name": fn["name"], "args": fn["arguments"],
                "id": call["id"], "error": "invalid JSON",
                "type": "invalid_tool_call"}
    return {"name": fn["name"], "args": args, "id": call["id"],
            "type": "tool_call"}


def to_messages(raw: list[dict[str, Any]]) -> list[BaseMessage]:
    """Turn checked wire messages into LangChain messages."""
    out: list[BaseMessage] = []
    names: dict[str, str] = {}  # tool_call_id -> tool name
    for m in raw:
        role, content = m["role"], _content(m.get("content"))
        if role in ("system", "developer"):
            extra = {"__openai_role__": role} if (
                role == "developer") else {}
            out.append(SystemMessage(content,
                                     additional_kwargs=extra))
        elif role == "user":
            out.append(HumanMessage(content, name=m.get("name")))
        elif role == "assistant":
            raw_calls = m.get("tool_calls") or []
            calls = [_lc_call(c) for c in raw_calls]
            for c in calls:
                names[c["id"]] = c["name"]
            out.append(AIMessage(
                content, name=m.get("name"),
                tool_calls=[c for c in calls
                            if c["type"] == "tool_call"],
                invalid_tool_calls=[c for c in calls
                                    if c["type"] != "tool_call"]))
        else:
            call_id = m["tool_call_id"]
            out.append(ToolMessage(content, tool_call_id=call_id,
                                   name=names.get(call_id)))
    return out


# ---------------------------------------------------------------
# The model's answer -> the wire
# ---------------------------------------------------------------


@dataclass
class Reply:
    """What the server sends back, before it becomes JSON."""

    text: str
    calls: list[dict[str, Any]]  # wire tool calls
    finish: str                  # stop, tool_calls or length
    prompt_tokens: int
    completion_tokens: int
    reasoning: str = ""
    notes: list[str] = field(default_factory=list)

    def usage(self) -> dict[str, Any]:
        """The `usage` object of the response."""
        out: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens":
                self.prompt_tokens + self.completion_tokens,
        }
        if self.reasoning:
            out["completion_tokens_details"] = {
                "reasoning_tokens": tokens.count(self.reasoning)}
        return out


def words(text: str) -> list[str]:
    """Word-sized pieces of a text; they join back exactly."""
    return [w for w in re.split(r"(?<=\S)(?=\s)", text) if w]


_ARG_PIECE = re.compile(
    r"[A-Za-z]+|[0-9]{1,3}|\s+|[^\sA-Za-z0-9]+")


def arg_pieces(text: str) -> list[str]:
    """Token-like pieces of an arguments string (exact join)."""
    return _ARG_PIECE.findall(text)


def _sha(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_content(content: Any) -> tuple[str, str]:
    """Return (text, reasoning) of AIMessage content."""
    if isinstance(content, str):
        return content, ""
    text: list[str] = []
    reasoning: list[str] = []
    for b in content or []:
        if isinstance(b, str):
            text.append(b)
        elif b.get("type") == "text":
            text.append(str(b.get("text", "")))
        elif b.get("type") == "reasoning":
            reasoning.append(str(b.get("reasoning", "")))
    return "".join(text), " ".join(reasoning)


def wire_calls(msg: AIMessage) -> list[dict[str, Any]]:
    """The tool calls of a message in wire form."""
    out = []
    pairs = [(c["name"], json.dumps(c["args"], separators=(
        ",", ":")), c.get("id")) for c in msg.tool_calls]
    pairs += [(c.get("name") or "", c.get("args") or "",
               c.get("id")) for c in msg.invalid_tool_calls]
    for i, (name, args, call_id) in enumerate(pairs):
        call_id = call_id or f"call_{_sha(i, name, args)[:12]}"
        out.append({"id": call_id, "type": "function",
                    "function": {"name": name,
                                 "arguments": args}})
    return out


def _take(
    text: str, budget: int, split: Any
) -> tuple[str, int]:
    """The longest run of pieces that fits in `budget` tokens."""
    kept: list[str] = []
    used = 0
    for piece in split(text):
        n = tokens.count(piece)
        if used + n > budget:
            break
        kept.append(piece)
        used += n
    return "".join(kept), used


def fit_budget(
    reasoning: str, text: str, calls: list[dict[str, Any]],
    limit: int,
) -> tuple[str, str, list[dict[str, Any]], bool]:
    """Cut an answer to `limit` tokens, as max_tokens does.

    Reasoning, then text, then tool calls use up the budget. A
    tool call that does not fit keeps a cut-off arguments string
    (broken JSON, as a real server would send); later calls drop.
    """
    left, cut = limit, False
    kept_parts: list[str] = []
    for part in (reasoning, text):
        if cut:
            kept_parts.append("")
            continue
        kept, used = _take(part, left, words)
        cut = kept != part
        kept_parts.append(kept)
        left -= used
    kept_calls: list[dict[str, Any]] = []
    for call in calls:
        name = call["function"]["name"]
        need = tokens.count(name)
        if cut or need > left:
            cut = True
            break
        args = call["function"]["arguments"]
        part, used = _take(args, left - need, arg_pieces)
        kept_calls.append({**call, "function": {
            "name": name, "arguments": part}})
        left -= need + used
        if part != args:
            cut = True
            break
    return kept_parts[0], kept_parts[1], kept_calls, cut


def count_reply(
    reasoning: str, text: str, calls: list[dict[str, Any]]
) -> int:
    """Completion tokens by the rule of `larch.tokens`."""
    return tokens.count(reasoning) + tokens.count(text) + sum(
        tokens.count(c["function"]["name"])
        + tokens.count(c["function"]["arguments"]) for c in calls)


def cut_at_stop(text: str, stop: Any) -> tuple[str, bool]:
    """Cut text before the first stop sequence it contains."""
    if isinstance(stop, str):
        stop = [stop]
    hits = [text.index(s) for s in stop or [] if s and s in text]
    if not hits:
        return text, False
    return text[:min(hits)], True


def make_reply(
    msg: AIMessage, body: dict[str, Any], prompt_tokens: int
) -> Reply:
    """Shape the model's message as the request asked."""
    text, reasoning = split_content(msg.content)
    calls = wire_calls(msg)
    changed = False
    if calls and body.get("tool_choice") == "none":
        calls, changed = [], True
    single = body.get("parallel_tool_calls") is False
    if len(calls) > 1 and single:
        calls, changed = calls[:1], True
    text, stopped = cut_at_stop(text, body.get("stop"))
    changed = changed or stopped
    finish = "tool_calls" if calls else "stop"
    if msg.response_metadata.get("finish_reason") == "length":
        finish = "length"
    limit = body.get("max_completion_tokens") or body.get(
        "max_tokens")
    if limit is not None:
        reasoning, text, calls, cut = fit_budget(
            reasoning, text, calls, limit)
        if cut:
            finish, changed = "length", True
    usage = msg.usage_metadata or {}
    prompt = usage.get("input_tokens", prompt_tokens)
    done = None if changed else usage.get("output_tokens")
    if done is None:
        done = count_reply(reasoning, text, calls)
    return Reply(text, calls, finish, prompt, done, reasoning)


def response_id(n: int, body: Any) -> str:
    """A deterministic id: request number and body digest."""
    return f"chatcmpl-{_sha(n, body)[:24]}"


def created() -> int:
    """Unix time of the virtual clock (world time read as UTC)."""
    return EPOCH + int(clock.elapsed())


def completion_body(
    rid: str, when: int, model: str, reply: Reply
) -> dict[str, Any]:
    """The JSON body of a non-streamed chat completion."""
    empty = not reply.text and reply.calls
    content = None if empty else reply.text
    message: dict[str, Any] = {
        "role": "assistant", "content": content, "refusal": None}
    if reply.reasoning:
        message["reasoning_content"] = reply.reasoning
    if reply.calls:
        message["tool_calls"] = reply.calls
    return {
        "id": rid, "object": "chat.completion", "created": when,
        "model": model,
        "choices": [{"index": 0, "message": message,
                     "logprobs": None,
                     "finish_reason": reply.finish}],
        "usage": reply.usage(),
        "system_fingerprint": FINGERPRINT,
    }


def stream_chunks(
    rid: str, when: int, model: str, reply: Reply,
    include_usage: bool,
) -> list[dict[str, Any]]:
    """The chunks of a streamed chat completion, in order."""

    def chunk(delta: dict[str, Any],
              finish: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": rid, "object": "chat.completion.chunk",
            "created": when, "model": model,
            "system_fingerprint": FINGERPRINT,
            "choices": [{"index": 0, "delta": delta,
                         "logprobs": None,
                         "finish_reason": finish}],
        }
        if include_usage:
            out["usage"] = None
        return out

    first = "" if (reply.text or not reply.calls) else None
    out = [chunk({"role": "assistant", "content": first})]
    out += [chunk({"reasoning_content": w})
            for w in words(reply.reasoning)]
    out += [chunk({"content": w}) for w in words(reply.text)]
    for i, call in enumerate(reply.calls):
        fn = call["function"]
        out.append(chunk({"tool_calls": [{
            "index": i, "id": call["id"], "type": "function",
            "function": {"name": fn["name"], "arguments": ""}}]}))
        out += [chunk({"tool_calls": [{
            "index": i, "function": {"arguments": piece}}]})
            for piece in arg_pieces(fn["arguments"])]
    out.append(chunk({}, reply.finish))
    if include_usage:
        last = chunk({})
        last["choices"] = []
        last["usage"] = reply.usage()
        out.append(last)
    return out


# ---------------------------------------------------------------
# Models and embeddings
# ---------------------------------------------------------------


def model_card(name: str) -> dict[str, Any]:
    """One entry of GET /v1/models."""
    return {"id": name, "object": "model", "created": EPOCH,
            "owned_by": "larch"}


def embedding_inputs(body: Any) -> list[str]:
    """The texts of an embeddings request (or a 400 error)."""
    if not isinstance(body, dict):
        raise bad("the request body must be a JSON object")
    if not isinstance(body.get("model"), str):
        raise bad("missing required parameter: 'model'", "model")
    x = body.get("input")
    if isinstance(x, str):
        return [x]
    if isinstance(x, list) and x and all(
            isinstance(s, str) for s in x):
        return list(x)
    if isinstance(x, list) and x and all(
            isinstance(s, (int, list)) for s in x):
        raise bad(
            "this server embeds text, not token arrays; create "
            "OpenAIEmbeddings(..., check_embedding_ctx_length="
            "False) so that it sends text", "input")
    raise bad("'input' must be a string or an array of strings",
              "input")


def embeddings_body(
    vectors: list[list[float]], model: str, encoding: str,
    prompt_tokens: int,
) -> dict[str, Any]:
    """The JSON body of an embeddings response."""
    data = []
    for i, vec in enumerate(vectors):
        vec = [round(float(x), 6) for x in vec]
        emb: Any = vec
        if encoding == "base64":  # little-endian float32
            raw = struct.pack(f"<{len(vec)}f", *vec)
            emb = base64.b64encode(raw).decode("ascii")
        data.append({"object": "embedding", "index": i,
                     "embedding": emb})
    return {"object": "list", "data": data, "model": model,
            "usage": {"prompt_tokens": prompt_tokens,
                      "total_tokens": prompt_tokens}}
