"""Chat models whose brain is a Python function.

`PolicyChatModel` is a real LangChain chat model: it streams,
batches, binds tools, returns structured output, reports token
usage and works inside `create_agent` and LangGraph. What it
says is decided by a *policy*: a function that receives a
`Turn` (the messages, the bound tools, the requested format and
a seeded random generator) and returns an `AIMessage`, a string,
a tool call or a dict of structured data.

Helpers build the common policies: `scripted(...)` replays
prepared steps, `echo()` paraphrases the user, and
`get_model()` returns the reader's model (the simulator of
`larch.sim` by default, or any real model by name).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import weakref
from collections.abc import AsyncIterator, Callable, Iterator
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelRateLimitError,
)
from langchain_core.language_models import (
    BaseChatModel,
    LanguageModelInput,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.output_parsers import (
    JsonOutputKeyToolsParser,
    JsonOutputParser,
    PydanticOutputParser,
    PydanticToolsParser,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
)
from langchain_core.runnables import (
    Runnable,
    RunnableMap,
    RunnablePassthrough,
)
from langchain_core.utils.function_calling import (
    convert_to_json_schema,
    convert_to_openai_tool,
)
from pydantic import BaseModel, ConfigDict, PrivateAttr

from larch import clock, tokens

# ---------------------------------------------------------------
# The Turn: what a policy sees
# ---------------------------------------------------------------


def text_of(message: BaseMessage) -> str:
    """Plain text of a message (text blocks only)."""
    if isinstance(message.content, str):
        return message.content
    return "".join(
        b if isinstance(b, str) else str(b.get("text", ""))
        for b in message.content
        if isinstance(b, str) or b.get("type") == "text"
    )


@dataclass
class Turn:
    """Everything a policy may look at for one model call."""

    messages: list[BaseMessage]
    tools: list[dict[str, Any]]
    tool_choice: str | None
    response_format: dict[str, Any] | None
    model: PolicyChatModel
    rng: random.Random
    call: int = 0
    parallel_tool_calls: bool | None = None
    response_name: str | None = None
    input_tokens: int = 0
    digest: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def system(self) -> str:
        """Text of all system messages."""
        return "\n".join(
            text_of(m) for m in self.messages
            if isinstance(m, SystemMessage)
        )

    @property
    def last_human(self) -> str:
        """Text of the last human message ('' if none)."""
        for m in reversed(self.messages):
            if isinstance(m, HumanMessage):
                return text_of(m)
        return ""

    def since_human(self) -> list[BaseMessage]:
        """Messages after the last human message."""
        for i in range(len(self.messages) - 1, -1, -1):
            if isinstance(self.messages[i], HumanMessage):
                return self.messages[i + 1:]
        return list(self.messages)

    @property
    def tool_results(self) -> list[ToolMessage]:
        """Tool messages since the last human message."""
        return [
            m for m in self.since_human()
            if isinstance(m, ToolMessage)
        ]

    @property
    def tool_names(self) -> list[str]:
        """Names of the bound tools."""
        return [t["function"]["name"] for t in self.tools]

    def tool(self, name: str) -> dict[str, Any] | None:
        """The bound tool called `name`, or None."""
        for t in self.tools:
            if t["function"]["name"] == name:
                return t
        return None

    @property
    def forced_tool(self) -> str | None:
        """The tool the model must call, if exactly one."""
        if self.tool_choice in self.tool_names:
            return self.tool_choice
        if self.tool_choice == "any" and len(self.tools) == 1:
            return self.tool_names[0]
        return None

    @property
    def must_call_tool(self) -> bool:
        """True when tool_choice forces some tool call."""
        return self.forced_tool is not None or (
            self.tool_choice == "any" and bool(self.tools)
        )

    def fresh_rng(self) -> random.Random:
        """A new generator in the state `rng` started in."""
        return random.Random(int(self.digest[:16], 16))


Policy = Callable[[Turn], Any]

# ---------------------------------------------------------------
# Small builders for policy outputs
# ---------------------------------------------------------------


def call(name: str, /, **args: Any) -> dict[str, Any]:
    """One tool call, e.g. call("get_order", order_id="LL-1")."""
    return {"name": name, "args": args, "id": None,
            "type": "tool_call"}


def say(text: str) -> AIMessage:
    """A final answer."""
    return AIMessage(content=text)


def think(
    reasoning: str, then: str | dict | list = ""
) -> AIMessage:
    """A reasoning block followed by an answer or tool calls."""
    content: list[str | dict] = [
        {"type": "reasoning", "reasoning": reasoning}
    ]
    calls: list[dict] = []
    if isinstance(then, str):
        if then:
            content.append({"type": "text", "text": then})
    elif isinstance(then, dict):
        calls = [then]
    else:
        calls = list(then)
    return AIMessage(content=content, tool_calls=calls)


def _is_call(x: Any) -> bool:
    return isinstance(x, dict) and x.get("type") == "tool_call"


# ---------------------------------------------------------------
# Hashing: deterministic ids and random generators
# ---------------------------------------------------------------


def _strip_ids(x: Any) -> Any:
    """Drop volatile keys (ids, stream indexes) from content."""
    if isinstance(x, dict):
        return {k: _strip_ids(v) for k, v in x.items()
                if k not in ("id", "index")}
    if isinstance(x, list):
        return [_strip_ids(v) for v in x]
    return x


def _message_key(m: BaseMessage) -> list[Any]:
    """What a message contributes to the conversation's hash.

    Only what survives a provider's wire format counts (a tool
    message's name and status do not travel over OpenAI's
    format), so a model decides alike in process and over HTTP.
    """
    content = _strip_ids(m.content)
    if content == [] or content is None:
        content = ""
    key: list[Any] = [m.type, content]
    if isinstance(m, AIMessage):
        key.append([[c["name"], c["args"]] for c in m.tool_calls])
    return key


def _sha(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------
# Tool choice and response formats
# ---------------------------------------------------------------


def _normalize_choice(choice: Any, names: list[str]) -> str:
    """Map every provider spelling of tool_choice to one."""
    if choice is True or choice in ("any", "required"):
        return "any"
    if choice in ("auto", "none"):
        return choice
    if isinstance(choice, dict):
        if choice.get("type") in ("any", "required"):
            return "any"
        fn = choice.get("function") or {}
        choice = fn.get("name") or choice.get("name")
    if isinstance(choice, str) and choice in names:
        return choice
    raise ValueError(
        f"tool_choice {choice!r} names no bound tool; "
        f"bound tools: {names}"
    )


def _response_schema(
    fmt: Any,
) -> tuple[str | None, dict[str, Any] | None]:
    """Return (name, JSON schema) of a requested format."""
    if fmt is None:
        return None, None
    if isinstance(fmt, dict) and fmt.get("type") == "json_object":
        return "json", {}
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
        spec = fmt.get("json_schema", {})
        return spec.get("name"), dict(spec.get("schema", {}))
    if isinstance(fmt, type) and issubclass(fmt, BaseModel):
        return fmt.__name__, fmt.model_json_schema()
    schema = convert_to_json_schema(fmt)
    return schema.get("title"), schema


def best_tool_for(
    data: dict[str, Any], tools: list[dict[str, Any]]
) -> str | None:
    """The bound tool whose parameters best fit `data` keys."""
    best, best_score = None, None
    for t in tools:
        params = t["function"].get("parameters", {})
        props = set(params.get("properties", {}))
        need = set(params.get("required", []))
        keys = set(data)
        score = (len(keys & props) - 2 * len(keys - props)
                 - 2 * len(need - keys))
        # ties go to the later tool: create_agent appends its
        # structured-output tools after the ordinary tools
        if best_score is None or score >= best_score:
            best, best_score = t["function"]["name"], score
    return best


# ---------------------------------------------------------------
# The model
# ---------------------------------------------------------------

_REGISTRY: list[weakref.ref] = []
_COUNT_LOCK = threading.Lock()


def _policy_name(policy: Any) -> str:
    return (getattr(policy, "fingerprint", None)
            or getattr(policy, "__qualname__", None)
            or type(policy).__name__)


class PolicyChatModel(BaseChatModel):
    """A LangChain chat model driven by a Python policy."""

    policy: Policy
    model_name: str = "larch-sim-1"
    tokens_per_second: float = 60
    first_token_delay: float = 0.4
    context_window: int = 32000
    seed: int = 0
    price_in: float = 0.50   # USD per million input tokens
    price_out: float = 1.50  # USD per million output tokens
    fail_on: Sequence[int] = ()
    fail_with: Any = None
    temperature: float | None = None  # accepted, not used
    max_tokens: int | None = None     # cuts long answers

    model_config = ConfigDict(
        extra="forbid", arbitrary_types_allowed=True
    )
    _calls: int = PrivateAttr(default=0)
    _last_turn: Turn | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any, /) -> None:
        """Register the model so `larch.reset()` finds it."""
        super().model_post_init(context)
        _REGISTRY.append(weakref.ref(self))

    # --- identity, profile, tokens --------------------------

    @property
    def _llm_type(self) -> str:
        return "larch-policy"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "policy": _policy_name(self.policy),
            "seed": self.seed,
            "tokens_per_second": self.tokens_per_second,
            "first_token_delay": self.first_token_delay,
            "context_window": self.context_window,
            "max_tokens": self.max_tokens,
        }

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "larch"
        params["ls_model_name"] = self.model_name
        return params

    def _resolve_model_profile(self) -> Any:
        return {
            "name": self.model_name,
            "max_input_tokens": self.context_window,
            "max_output_tokens": 4096,
            "text_inputs": True,
            "text_outputs": True,
            "image_inputs": False,
            "tool_calling": True,
            "tool_choice": True,
            "tool_call_streaming": True,
            "structured_output": True,
            "reasoning_output": False,
        }

    def get_num_tokens(self, text: str) -> int:
        """Tokens in a text, by the rule of `larch.tokens`."""
        return tokens.count(text)

    def get_token_ids(self, text: str) -> list[int]:
        """Stable numeric ids for the pieces of a text."""
        return [
            int(hashlib.sha256(p.encode()).hexdigest()[:6], 16)
            for p in tokens.pieces(text)
        ]

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage],
        tools: Sequence[Any] | None = None,
    ) -> int:
        """Tokens of messages (+4 each) and tool schemas."""
        return tokens.count_messages(messages, tools)

    @property
    def calls(self) -> int:
        """Number of calls made to this model so far."""
        return self._calls

    @property
    def last_turn(self) -> Turn | None:
        """The Turn of the most recent call."""
        return self._last_turn

    # --- binding ---------------------------------------------

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Any = None,
        parallel_tool_calls: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tools (functions, BaseTools, models, dicts)."""
        formatted = [tokens.tool_schema(t) for t in tools]
        names = [t["function"]["name"] for t in formatted]
        if tool_choice is not None:
            kwargs["tool_choice"] = _normalize_choice(
                tool_choice, names
            )
        if parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = parallel_tool_calls
        return self.bind(tools=formatted, **kwargs)

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        method: str = "function_calling",
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Return output shaped by a pydantic model, TypedDict
        or JSON schema. `method` is "function_calling" (a forced
        tool call), "json_schema" or "json_mode" (JSON text)."""
        if kwargs:
            raise ValueError(f"unsupported arguments {kwargs}")
        is_model = isinstance(schema, type) and issubclass(
            schema, BaseModel
        )
        name = convert_to_openai_tool(schema)["function"]["name"]
        trace = {"kwargs": {"method": method}, "schema": schema}
        parser: Runnable
        if method == "function_calling":
            llm = self.bind_tools(
                [schema], tool_choice=name,
                ls_structured_output_format=trace,
            )
            parser = (
                PydanticToolsParser(
                    tools=[schema], first_tool_only=True)
                if is_model else JsonOutputKeyToolsParser(
                    key_name=name, first_tool_only=True)
            )
        elif method in ("json_schema", "json_mode"):
            fmt: dict[str, Any] = {"type": "json_object"}
            if method == "json_schema":
                fmt = {"type": "json_schema", "json_schema": {
                    "name": name,
                    "schema": convert_to_json_schema(schema)}}
            llm = self.bind(
                response_format=fmt,
                ls_structured_output_format=trace,
            )
            parser = (
                PydanticOutputParser(pydantic_object=schema)
                if is_model else JsonOutputParser()
            )
        else:
            raise ValueError(f"unknown method {method!r}")
        if not include_raw:
            return llm | parser
        with_parsed = RunnablePassthrough.assign(
            parsed=itemgetter("raw") | parser,
            parsing_error=lambda _: None,
        )
        no_parse = RunnablePassthrough.assign(
            parsed=lambda _: None)
        return RunnableMap(raw=llm) | with_parsed.with_fallbacks(
            [no_parse], exception_key="parsing_error"
        )

    # --- one call ---------------------------------------------

    def _count_call(self) -> int:
        with _COUNT_LOCK:
            self._calls += 1
            return self._calls

    def _make_turn(
        self, messages: list[BaseMessage], kwargs: dict[str, Any]
    ) -> Turn:
        tools = [tokens.tool_schema(t)
                 for t in kwargs.get("tools") or []]
        choice = kwargs.get("tool_choice")
        name, schema = _response_schema(
            kwargs.get("response_format"))
        digest = _sha(
            self.model_name, self.seed,
            [_message_key(m) for m in messages],
            [t["function"]["name"] for t in tools], choice,
            schema,
        )
        n_in = tokens.count_messages(messages, tools)
        if schema is not None:
            n_in += tokens.count(
                json.dumps(schema, sort_keys=True))
        return Turn(
            messages=list(messages), tools=tools,
            tool_choice=choice, response_format=schema,
            model=self, rng=random.Random(int(digest[:16], 16)),
            call=self._count_call(),
            parallel_tool_calls=kwargs.get("parallel_tool_calls"),
            response_name=name, input_tokens=n_in, digest=digest,
        )

    def _fault(self, n: int) -> BaseException:
        error = self.fail_with
        message = f"larch: simulated rate limit (HTTP 429), " \
                  f"call {n}"
        if error is None:
            return ModelRateLimitError(message)
        if isinstance(error, type):
            return error(message)
        return error

    def _respond(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None,
        kwargs: dict[str, Any],
    ) -> AIMessage:
        """Run the policy once and return the finished message."""
        turn = self._make_turn(messages, kwargs)
        self._last_turn = turn
        if turn.input_tokens > self.context_window:
            raise ContextOverflowError(
                f"larch: the input has {turn.input_tokens} "
                f"tokens; "
                f"the context window of {self.model_name} is "
                f"{self.context_window}"
            )
        if turn.call in self.fail_on:
            raise self._fault(turn.call)
        message = _to_message(self.policy(turn), turn)
        return self._finish(message, turn, stop)

    def _finish(
        self, msg: AIMessage, turn: Turn, stop: list[str] | None
    ) -> AIMessage:
        calls = [dict(c) for c in msg.tool_calls]
        if turn.tool_choice == "none":
            calls = []
        if turn.parallel_tool_calls is False:
            calls = calls[:1]
        content = msg.content
        finish = "tool_calls" if calls else "stop"
        if isinstance(content, str):
            content, cut = _cut(content, stop, self.max_tokens)
            if cut:
                finish = "length" if cut == "length" else finish
        for i, c in enumerate(calls):
            c["type"] = "tool_call"
            if not c.get("id"):
                h = _sha(turn.digest, i, c["name"], c["args"])
                c["id"] = f"call_{h[:12]}"
        out_text = tokens.content_text(content)
        n_out = tokens.count(out_text) + sum(
            tokens.count(c["name"]) + tokens.count(
                json.dumps(c["args"])) for c in calls)
        usage: dict[str, Any] = {
            "input_tokens": turn.input_tokens,
            "output_tokens": n_out,
            "total_tokens": turn.input_tokens + n_out,
        }
        reasoning = _reasoning_text(content)
        if reasoning:
            usage["output_token_details"] = {
                "reasoning": tokens.count(reasoning)}
        h = _sha(turn.digest, _strip_ids(content),
                 [[c["name"], c["args"]] for c in calls])
        return AIMessage(
            content=content,
            tool_calls=calls,
            id=f"larch-{h[:12]}",
            name=msg.name,
            usage_metadata=usage,
            response_metadata={
                "model_name": self.model_name,
                "finish_reason": finish,
                "model_provider": "larch",
            },
            additional_kwargs=dict(msg.additional_kwargs),
        )

    def _latency(self, message: AIMessage) -> float:
        n_out = (message.usage_metadata or {}).get(
            "output_tokens", 0)
        speed = self.tokens_per_second
        return self.first_token_delay + n_out / speed

    # --- the four LangChain entry points ------------------------

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self._respond(messages, stop, kwargs)
        clock.sleep(self._latency(message))
        return ChatResult(
            generations=[ChatGeneration(message=message)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self._respond(messages, stop, kwargs)
        await clock.asleep(self._latency(message))
        return ChatResult(
            generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message = self._respond(messages, stop, kwargs)
        clock.sleep(self.first_token_delay)
        for chunk, n in _chunks(message):
            clock.sleep(n / self.tokens_per_second)
            yield ChatGenerationChunk(message=chunk)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        message = self._respond(messages, stop, kwargs)
        await clock.asleep(self.first_token_delay)
        for chunk, n in _chunks(message):
            await clock.asleep(n / self.tokens_per_second)
            yield ChatGenerationChunk(message=chunk)


# ---------------------------------------------------------------
# Output conversion and streaming chunks
# ---------------------------------------------------------------


def _to_message(out: Any, turn: Turn) -> AIMessage:
    """Turn whatever a policy returned into an AIMessage."""
    if isinstance(out, BaseModel) and not isinstance(
            out, BaseMessage):
        out = out.model_dump()
    if isinstance(out, AIMessage):
        msg = out
    elif isinstance(out, str):
        msg = AIMessage(content=out)
    elif _is_call(out):
        msg = AIMessage(content="", tool_calls=[out])
    elif isinstance(out, list) and all(_is_call(c) for c in out):
        msg = AIMessage(content="", tool_calls=out)
    elif isinstance(out, dict):
        return _data_message(out, turn)
    else:
        raise TypeError(
            f"a policy returned {type(out).__name__}; expected "
            "an AIMessage, str, call(...), list of calls or dict"
        )
    # a forced tool call must happen: JSON text becomes its args
    if (turn.must_call_tool and not msg.tool_calls
            and isinstance(msg.content, str)):
        try:
            data = json.loads(msg.content)
        except ValueError:
            return msg
        if isinstance(data, dict):
            return _data_message(data, turn)
    return msg


def _data_message(data: dict[str, Any], turn: Turn) -> AIMessage:
    """Structured data: JSON text, or args of the forced tool."""
    if turn.response_format is not None:
        return AIMessage(content=json.dumps(data))
    name = turn.forced_tool
    if name is None and turn.tool_choice == "any":
        name = best_tool_for(data, turn.tools)
    if name is None:
        return AIMessage(content=json.dumps(data))
    return AIMessage(content="", tool_calls=[call(name, **data)])


def _cut(
    text: str, stop: list[str] | None, max_tokens: int | None
) -> tuple[str, str]:
    """Apply stop sequences and max_tokens to a text."""
    reason = ""
    for s in stop or []:
        if s and s in text:
            text, reason = text[: text.index(s)], "stop"
    if max_tokens is not None and tokens.count(text) > max_tokens:
        words = re.split(r"(?<=\S)(?=\s)", text)
        kept, n = [], 0
        for w in words:
            n += tokens.count(w)
            if n > max_tokens:
                break
            kept.append(w)
        text, reason = "".join(kept), "length"
    return text, reason


def _reasoning_text(content: Any) -> str:
    if isinstance(content, str):
        return ""
    return " ".join(
        str(b.get("reasoning", "")) for b in content
        if isinstance(b, dict) and b.get("type") == "reasoning"
    )


def _words(text: str) -> list[str]:
    """Split text into word-sized pieces, spaces kept."""
    return [w for w in re.split(r"(?<=\S)(?=\s)", text) if w]


def _chunks(
    msg: AIMessage,
) -> Iterator[tuple[AIMessageChunk, int]]:
    """Yield (chunk, tokens in it) for a finished message."""
    meta = {"model_provider": "larch"}
    if isinstance(msg.content, str):
        for w in _words(msg.content):
            yield AIMessageChunk(
                content=w, id=msg.id, response_metadata=dict(meta)
            ), tokens.count(w)
    else:
        for i, block in enumerate(msg.content):
            if isinstance(block, str):
                block = {"type": "text", "text": block}
            key = {"text": "text", "reasoning": "reasoning"}.get(
                block.get("type", ""))
            if key is None:
                yield AIMessageChunk(
                    content=[{**block, "index": i}], id=msg.id,
                    response_metadata=dict(meta),
                ), tokens.count(tokens.content_text([block]))
                continue
            for w in _words(str(block.get(key, ""))):
                part = {"type": block["type"], key: w, "index": i}
                yield AIMessageChunk(
                    content=[part], id=msg.id,
                    response_metadata=dict(meta),
                ), tokens.count(w)
    for i, c in enumerate(msg.tool_calls):
        args = json.dumps(c["args"])
        pieces = _words(args) or [args]
        for j, piece in enumerate(pieces):
            first = j == 0
            empty: Any = "" if isinstance(msg.content, str) \
                else []
            yield AIMessageChunk(
                content=empty,
                id=msg.id,
                tool_call_chunks=[tool_call_chunk(
                    name=c["name"] if first else None,
                    args=piece,
                    id=c["id"] if first else None,
                    index=i,
                )],
                response_metadata=dict(meta),
            ), tokens.count(piece) + (
                tokens.count(c["name"]) if first else 0)
    yield AIMessageChunk(
        content="" if isinstance(msg.content, str) else [],
        id=msg.id,
        usage_metadata=msg.usage_metadata,
        response_metadata=dict(msg.response_metadata),
        chunk_position="last",
    ), 0


# ---------------------------------------------------------------
# Scripted models
# ---------------------------------------------------------------


class ScriptExhausted(RuntimeError):
    """A scripted model was called more often than it had
    steps."""


class Script:
    """A policy that replays steps in order, one per call."""

    def __init__(self, steps: Sequence[Any], loop: bool = False):
        self.steps = list(steps)
        self.loop = loop
        self.position = 0
        self._lock = threading.Lock()
        self.fingerprint = "Script:" + _sha(
            [repr(s) for s in self.steps], loop)[:12]

    def reset(self) -> None:
        """Start again from the first step."""
        self.position = 0

    def __call__(self, turn: Turn) -> Any:
        with self._lock:
            if self.position >= len(self.steps):
                if not (self.loop and self.steps):
                    raise ScriptExhausted(self._explain(turn))
                self.position = 0
            step = self.steps[self.position]
            self.position += 1
        if callable(step) and not isinstance(
                step, (dict, BaseMessage, BaseModel)):
            step = step(turn)
        return step

    def _explain(self, turn: Turn) -> str:
        asked = turn.last_human[:60]
        return (
            f"the scripted model has {len(self.steps)} step(s) "
            "and "
            f"all were used; call {turn.call} asked for another "
            f"(last human message: {asked!r}). Add a step, or "
            "pass loop=True to start again."
        )

    def __repr__(self) -> str:
        return f"Script({len(self.steps)} steps)"


def scripted(
    *steps: Any, loop: bool = False, **model_kwargs: Any
) -> PolicyChatModel:
    """A model that replays `steps`, one per call.

    A step is a str (final text), an AIMessage, call(...), a list
    of calls (parallel tool calls), a dict of structured data, or
    a function of the Turn returning any of these.
    """
    return PolicyChatModel(
        policy=Script(steps, loop=loop), **model_kwargs)


# ---------------------------------------------------------------
# Echo
# ---------------------------------------------------------------

_SWAP = {
    "i": "you", "me": "you", "my": "your", "mine": "yours",
    "myself": "yourself", "am": "are", "we": "you", "us": "you",
    "our": "your", "ours": "yours", "i'm": "you're",
    "i've": "you've", "i'd": "you'd", "i'll": "you'll",
}


def _echo_policy(turn: Turn) -> str:
    text = " ".join(turn.last_human.split()[:40]) or "nothing"
    words = []
    for i, w in enumerate(text.split(" ")):
        core = w.rstrip("?.!,;:")
        tail = w[len(core):]
        swap = _SWAP.get(core.lower())
        if swap is not None:
            words.append(swap + tail)
        elif i == 0 and core[:1].isupper() and core[1:].islower():
            words.append(w[0].lower() + w[1:])
        else:
            words.append(w)
    said = " ".join(words)
    verb = "asked" if said.endswith("?") else "said"
    return f"You {verb}: {said}"


_echo_policy.fingerprint = "echo"  # type: ignore[attr-defined]


def echo(**kw: Any) -> PolicyChatModel:
    """A model that paraphrases the last human message."""
    return PolicyChatModel(policy=_echo_policy, **kw)


# ---------------------------------------------------------------
# The reader's model
# ---------------------------------------------------------------


def get_model(name: str | None = None, **kw: Any) -> Any:
    """Return the reader's model.

    `name` (or the environment variable LARCH_MODEL) is "sim"
    (default), "sim-weak" or "sim-strong" for the simulator, or
    any model string for `init_chat_model`, such as
    "ollama:qwen3:4b" or "openai:gpt-6-luna".
    A real model gets the seed only if its class has that field:
    ChatOpenAI and ChatOllama do, ChatAnthropic does not.

    The default simulator is steady: without a seed it makes no
    random errors. Pass seed=0, 1, 2, ... to let it err at the
    rates of its skill level, as every measurement here does.
    """
    name = name or os.environ.get("LARCH_MODEL") or "sim"
    skills = {"sim": "good", "sim-good": "good",
              "sim-weak": "weak", "sim-strong": "strong"}
    if name in skills:
        from larch.sim import STEADY, shop_model
        if skills[name] == "good" and kw.get("seed") is None:
            kw = {**STEADY, **kw, "seed": 0}
        return shop_model(skill=skills[name], **kw)
    from langchain.chat_models import init_chat_model
    seed = kw.pop("seed", None)
    try:
        model = init_chat_model(name, **kw)
        if seed is not None and "seed" in type(model).model_fields:
            model = init_chat_model(name, seed=seed, **kw)
        return model
    except ImportError as err:
        raise ImportError(
            f"larch.get_model({name!r}): the provider package is "
            f"not installed. {err}"
        ) from err


def reset_counters() -> None:
    """Zero call counters and rewind scripts of live models."""
    alive = []
    for ref in _REGISTRY:
        model = ref()
        if model is None:
            continue
        alive.append(ref)
        model._calls = 0
        model._last_turn = None
        rewind = getattr(model.policy, "reset", None)
        if callable(rewind):
            rewind()
    _REGISTRY[:] = alive
