"""Tests of larch.wire with real clients over loopback HTTP."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import httpx
import pytest
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

import larch
from larch import clock
from larch.models import (
    PolicyChatModel,
    call,
    echo,
    get_model,
    scripted,
    think,
)
from larch.shop.gold import agent_tasks
from larch.shop.tools import SUPPORT
from larch.wire import Fault, serve
from larch.wire.protocol import EPOCH

AUTH = {"Authorization": "Bearer larch"}


def post(srv, body, path="/chat/completions", key="larch"):
    """POST JSON with urllib; return (status, headers, body)."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = body if isinstance(body, bytes) else json.dumps(
        body).encode()
    req = urllib.request.Request(srv.base_url + path, data=data,
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), json.loads(r.read())
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), json.loads(err.read())


def sse(srv, body):
    """Stream with httpx; return the data lines (JSON text)."""
    with httpx.stream("POST", srv.base_url + "/chat/completions",
                      json=body, headers=AUTH, timeout=10) as r:
        assert r.status_code == 200
        assert r.headers["content-type"] == "text/event-stream"
        return [line[6:] for line in r.iter_lines()
                if line.startswith("data: ")]


def user(text):
    return {"model": "larch-sim-1",
            "messages": [{"role": "user", "content": text}]}


def client(srv, **kw):
    return ChatOpenAI(model="larch-sim-1", api_key="larch",
                      base_url=srv.base_url, **kw)


@tool
def get_order(order_id: str) -> dict:
    """Look up an order by its id, such as LL-10423."""
    return {"order_id": order_id, "status": "delivered"}


class Verdict(BaseModel):
    order_id: str
    refundable: bool


LOOPBACK = ("127.0.0.1", "localhost", "::1")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Fresh clock; any connection beyond loopback fails."""
    connect = socket.socket.connect

    def guarded(sock, address):
        host = address[0] if isinstance(address, tuple) else ""
        if host not in LOOPBACK:
            raise RuntimeError(
                f"network use in a test: {address}")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    clock.reset()
    yield


# --- plain HTTP clients -----------------------------------------


def test_urllib_round_trip():
    model = scripted("Hello! How can I help?")
    with serve(model) as srv:
        status, headers, body = post(srv, user("Hi"))
        assert status == 200
        assert headers["x-request-id"] == "req_larch_000001"
        assert body["object"] == "chat.completion"
        assert body["id"].startswith("chatcmpl-")
        assert body["created"] == EPOCH
        assert body["model"] == "larch-sim-1"
        choice = body["choices"][0]
        assert choice["message"] == {
            "role": "assistant",
            "content": "Hello! How can I help?",
            "refusal": None}
        assert choice["finish_reason"] == "stop"
        usage = body["usage"]
        assert usage["total_tokens"] == (
            usage["prompt_tokens"] + usage["completion_tokens"])
        assert srv.calls == 1
        assert srv.requests == [user("Hi")]
        assert srv.responses == [body]
        assert srv.log == ["#1 /v1/chat/completions 200"]


def test_httpx_plain_and_streaming():
    text = "Your tent ships today from our warehouse."
    with serve(scripted(text, text)) as srv:
        r = httpx.post(srv.base_url + "/chat/completions",
                       json=user("Ship?"), headers=AUTH)
        message = r.json()["choices"][0]["message"]
        assert message["content"] == text
        body = {**user("Ship?"), "stream": True,
                "stream_options": {"include_usage": True}}
        events = sse(srv, body)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {
        "role": "assistant", "content": ""}
    deltas = [c["choices"][0]["delta"].get("content", "")
              for c in chunks if c["choices"]]
    assert "".join(deltas) == text
    assert len([d for d in deltas if d]) == len(text.split())
    finals = [c for c in chunks if c["choices"]
              and c["choices"][0]["finish_reason"]]
    assert finals[0]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["completion_tokens"] > 0
    assert all(c["usage"] is None for c in chunks[:-1])
    assert srv.responses[1] == chunks


def test_stream_tool_call_pieces():
    model = scripted([call("get_order", order_id="LL-10423"),
                      call("get_order", order_id="LL-10877")])
    tools = [{"type": "function", "function": {
        "name": "get_order", "parameters": {"type": "object"}}}]
    with serve(model) as srv:
        events = sse(srv, {**user("Two orders"), "tools": tools,
                           "stream": True})
    chunks = [json.loads(e) for e in events[:-1]]
    args = {0: "", 1: ""}
    ids = {}
    for c in chunks:
        for tc in c["choices"][0]["delta"].get("tool_calls", []):
            args[tc["index"]] += tc["function"]["arguments"]
            if "id" in tc:
                ids[tc["index"]] = tc["id"]
                assert tc["function"]["name"] == "get_order"
    assert json.loads(args[0]) == {"order_id": "LL-10423"}
    assert json.loads(args[1]) == {"order_id": "LL-10877"}
    assert set(ids) == {0, 1}
    pieces = [c for c in chunks if "tool_calls" in
              c["choices"][0]["delta"]]
    assert len(pieces) > 4  # arguments arrive in pieces
    last = chunks[-1]["choices"][0]
    assert last["finish_reason"] == "tool_calls"


def test_error_shapes_and_status_codes():
    with serve(echo()) as srv:
        status, _, body = post(srv, user("Hi"), key=None)
        assert status == 401
        assert body["error"]["code"] == "invalid_api_key"
        assert set(body["error"]) == {
            "message", "type", "param", "code"}
        status, _, body = post(srv, user("Hi"), path="/nothing")
        assert status == 404
        assert body["error"]["code"] == "unknown_url"
        status, _, body = post(srv, user("Hi"), path="/responses")
        assert status == 404
        message = body["error"]["message"]
        assert "use_responses_api=False" in message
        status, _, body = post(srv, b"{not json")
        assert status == 400
        empty = {"model": "m", "messages": []}
        status, _, body = post(srv, empty)
        assert status == 400
        assert body["error"]["param"] == "messages"
        lonely = {"model": "m", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "x",
             "content": "5"}]}
        status, _, body = post(srv, lonely)
        assert status == 400
        assert "tool_call_id" in body["error"]["param"]
        wrong = {**user("hi"), "tool_choice": {
            "type": "function", "function": {"name": "nope"}}}
        assert post(srv, wrong)[0] == 400
        bad_fmt = {**user("hi"),
                   "response_format": {"type": "xml"}}
        assert post(srv, bad_fmt)[0] == 400
        unanswered = {"model": "m", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {
                    "name": "f", "arguments": "{}"}}]},
            {"role": "user", "content": "and?"}]}
        assert post(srv, unanswered)[0] == 400


def test_model_failure_is_a_500():
    with serve(scripted("only one")) as srv:
        assert post(srv, user("a"))[0] == 200
        status, _, body = post(srv, user("b"))
    assert status == 500
    assert body["error"]["type"] == "server_error"
    assert "ScriptExhausted" in body["error"]["message"]


def test_request_fields_shape_the_answer():
    long = "one two three four five six seven eight"
    model = scripted(long, long, "stop here END and more",
                     [call("get_order", order_id="LL-1"),
                      call("get_order", order_id="LL-2")],
                     call("get_order", order_id="LL-10423"))
    tools = [{"type": "function", "function": {
        "name": "get_order", "parameters": {"type": "object"}}}]
    with serve(model) as srv:
        _, _, body = post(srv, {**user("x"), "max_tokens": 3})
        choice = body["choices"][0]
        assert choice["message"]["content"] == "one two three"
        assert choice["finish_reason"] == "length"
        assert body["usage"]["completion_tokens"] == 3
        _, _, body = post(srv, {**user("x"),
                                "max_completion_tokens": 5})
        assert body["choices"][0]["finish_reason"] == "length"
        _, _, body = post(srv, {**user("x"), "stop": ["END"]})
        message = body["choices"][0]["message"]
        assert message["content"] == "stop here "
        _, _, body = post(srv, {**user("x"), "tools": tools,
                                "parallel_tool_calls": False})
        message = body["choices"][0]["message"]
        assert len(message["tool_calls"]) == 1
        _, _, body = post(srv, {**user("x"), "tools": tools,
                                "max_tokens": 4})
        cut = body["choices"][0]
        assert cut["finish_reason"] == "length"
        args = cut["message"]["tool_calls"][0]["function"]
        with pytest.raises(ValueError):
            json.loads(args["arguments"])  # cut-off JSON


def test_reasoning_and_generic_brains():
    with serve(scripted(think("Greeting.", "Hi!"))) as srv:
        _, _, body = post(srv, user("hello"))
    message = body["choices"][0]["message"]
    assert message["content"] == "Hi!"
    assert message["reasoning_content"] == "Greeting."
    details = body["usage"]["completion_tokens_details"]
    assert details["reasoning_tokens"] > 0
    fake = GenericFakeChatModel(messages=iter(["plain fake"]))
    with serve(fake) as srv:
        _, _, body = post(srv, user("hello"))
    message = body["choices"][0]["message"]
    assert message["content"] == "plain fake"


def test_the_tests_are_offline():
    with pytest.raises(RuntimeError, match="network use"):
        socket.create_connection(("192.0.2.1", 443), timeout=1)


def test_default_model_is_the_simulator():
    larch.reset()
    with serve() as srv:
        sim = get_model("sim")
        assert isinstance(srv.model, PolicyChatModel)
        assert srv.model._identifying_params == (
            sim._identifying_params)
        status, _, body = post(srv, user("Hello there"))
    assert status == 200
    assert body["choices"][0]["message"]["content"]


def _calls(messages):
    return [(c["name"], c["args"]) for m in messages
            for c in getattr(m, "tool_calls", [])]


def _run(model, task):
    """One gold support task, from a fresh shop."""
    larch.reset()
    agent = create_agent(model, SUPPORT)
    ask = [("user", task.messages[0])]
    return agent.invoke({"messages": ask})


def test_sim_agent_with_shop_tools_over_http():
    """The simulator with the shop's SUPPORT tools decides the
    same over HTTP as directly (when the tools succeed)."""
    used_tools = 0
    for task_id in ("t04", "t07", "t11"):
        task = next(t for t in agent_tasks if t.id == task_id)
        direct = _run(get_model("sim"), task)
        with serve() as srv:  # _run resets the world first
            wired = _run(client(srv, max_retries=0), task)
            names = [t["function"]["name"]
                     for t in srv.requests[0]["tools"]]
            assert names == [t.name for t in SUPPORT]
            turns = [m for m in wired["messages"]
                     if m.type == "ai"]
            assert srv.calls == len(turns)
        calls = _calls(wired["messages"])
        assert calls == _calls(direct["messages"])
        final = wired["messages"][-1].content
        assert final and final == direct["messages"][-1].content
        used_tools += bool(calls)
    assert used_tools >= 1  # at least one task ran the tool loop


def test_tool_status_does_not_travel_on_the_wire():
    """Chat Completions has no field for ToolMessage.status: a
    tool error reaches the model as an ordinary tool message."""
    model = scripted(call("get_order", order_id="LL-99999"),
                     "Sorry, I cannot find that order.")
    larch.reset()
    with serve(model) as srv:
        agent = create_agent(client(srv, max_retries=0), SUPPORT)
        result = agent.invoke(
            {"messages": [("user", "Where is LL-99999?")]})
        seen = srv.model.last_turn.messages
    errors = [m for m in result["messages"]
              if getattr(m, "status", "") == "error"]
    assert len(errors) == 1  # the shop's tool reported not_found
    assert "not_found" in errors[0].content
    tool_seen = [m for m in seen if m.type == "tool"]
    assert tool_seen[0].content == errors[0].content
    assert tool_seen[0].status == "success"  # status was lost
    assert "status" not in srv.requests[1]["messages"][-1]


# --- ChatOpenAI and friends -------------------------------------


def test_chatopenai_invoke_stream_ainvoke():
    steps = ["Hello from the wire.", "Streaming works fine.",
             "Async works too."]
    with serve(scripted(*steps)) as srv:
        llm = client(srv, max_retries=0)
        reply = llm.invoke("Hi")
        assert reply.content == steps[0]
        assert reply.response_metadata["finish_reason"] == "stop"
        assert reply.usage_metadata["total_tokens"] > 0
        parts = list(client(srv, stream_usage=True).stream("Go"))
        assert "".join(p.content for p in parts) == steps[1]
        total = parts[0]
        for p in parts[1:]:
            total = total + p
        assert total.usage_metadata["output_tokens"] > 0
        assert srv.requests[1]["stream"] is True
        assert srv.requests[1]["stream_options"] == {
            "include_usage": True}
        reply = asyncio.run(llm.ainvoke("Async?"))
        assert reply.content == steps[2]


def test_chatopenai_tools_and_agent_loop():
    model = scripted(call("get_order", order_id="LL-10423"),
                     "Order LL-10423 was delivered.")
    with serve(model) as srv:
        llm = client(srv, max_retries=0)
        bound = llm.bind_tools([get_order])
        agent = create_agent(llm, [get_order])
        result = agent.invoke(
            {"messages": [("user", "Where is LL-10423?")]})
        last = result["messages"][-1]
        assert last.content == "Order LL-10423 was delivered."
        assert srv.calls == 2
        second = srv.requests[1]["messages"]
        assert [m["role"] for m in second] == [
            "user", "assistant", "tool"]
        call_id = second[1]["tool_calls"][0]["id"]
        assert second[2]["tool_call_id"] == call_id
        assert srv.requests[0]["tools"][0]["function"][
            "name"] == "get_order"
        assert bound is not None


def test_structured_output_both_methods():
    model = scripted(
        {"order_id": "LL-10423", "refundable": True},
        {"order_id": "LL-11502", "refundable": False})
    with serve(model) as srv:
        llm = client(srv, max_retries=0)
        got = llm.with_structured_output(Verdict).invoke("x")
        assert got == Verdict(order_id="LL-10423",
                              refundable=True)
        fmt = srv.requests[0]["response_format"]
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["name"] == "Verdict"
        fc = llm.with_structured_output(
            Verdict, method="function_calling")
        assert fc.invoke("y").order_id == "LL-11502"
        assert srv.requests[1]["tool_choice"] == {
            "type": "function", "function": {"name": "Verdict"}}


def test_init_chat_model_openai_prefix():
    with serve(scripted("Made by init_chat_model.")) as srv:
        llm = init_chat_model(
            "openai:larch-sim-1", api_key="larch",
            base_url=srv.base_url, max_retries=0)
        assert llm.invoke("hi").content == (
            "Made by init_chat_model.")


# --- faults -----------------------------------------------------


def test_client_retry_after_injected_429():
    faults = [Fault(at=1, status=429, retry_after=0.05)]
    with serve(scripted("Second time lucky."),
               faults=faults) as srv:
        reply = client(srv, max_retries=2).invoke("hi")
        assert reply.content == "Second time lucky."
        assert srv.calls == 2
        assert srv.log == ["#1 /v1/chat/completions 429",
                           "#2 /v1/chat/completions 200"]
        assert srv.responses[0]["error"]["code"] == (
            "rate_limit_exceeded")


def test_500_without_retries_raises():
    with serve(scripted("never sent"),
               faults=[Fault(at=1, status=500)]) as srv:
        with pytest.raises(Exception) as info:
            client(srv, max_retries=0).invoke("hi")
        assert "500" in str(info.value)
        assert srv.calls == 1


def test_client_timeout_on_slow_answer():
    srv = serve(scripted("too late"),
                faults=[Fault(at=1, delay=30.0)])
    try:
        start = time.perf_counter()
        with pytest.raises(Exception) as info:
            client(srv, timeout=0.5, max_retries=0).invoke("hi")
        assert time.perf_counter() - start < 5
        assert "imeout" in type(info.value).__name__
    finally:
        start = time.perf_counter()
        srv.close()
        assert time.perf_counter() - start < 3


def test_cut_stream_and_malformed_json():
    text = "a b c d e f g h"
    faults = [Fault(at=1, cut_stream_after=3),
              Fault(at=2, cut_stream_after=3),
              Fault(at=3, malformed=True)]
    with serve(scripted(text, text, text), faults=faults) as srv:
        with pytest.raises(Exception):
            list(client(srv, max_retries=0).stream("hi"))
        assert len(srv.responses[0]) == 3
        with pytest.raises(httpx.RemoteProtocolError):
            sse(srv, {**user("hi"), "stream": True})
        with pytest.raises(Exception):
            client(srv, max_retries=0).invoke("hi")
        assert isinstance(srv.responses[2], str)
        with pytest.raises(ValueError):
            json.loads(srv.responses[2])


def test_rate_limit_rpm_over_virtual_clock():
    with serve(scripted("ok", loop=True), rpm=2,
               real_delay=0.005) as srv:
        s1, h1, _ = post(srv, user("1"))
        s2, h2, _ = post(srv, user("2"))
        s3, h3, body = post(srv, user("3"))
        assert (s1, s2, s3) == (200, 200, 429)
        assert h1["x-ratelimit-limit-requests"] == "2"
        assert h1["x-ratelimit-remaining-requests"] == "1"
        assert h2["x-ratelimit-remaining-requests"] == "0"
        assert float(h3["retry-after"]) > 0
        assert h3["x-ratelimit-reset-requests"].endswith("s")
        assert body["error"]["code"] == "rate_limit_exceeded"
        assert body["error"]["type"] == "requests"
        reply = client(srv, max_retries=3).invoke("4")
        assert reply.content == "ok"
        assert srv.log[-1].endswith("200")
        assert clock.elapsed() >= 60


def test_rate_limit_tpm():
    words = " ".join(["word"] * 30)
    with serve(scripted(words, loop=True), tpm=50) as srv:
        assert post(srv, user("a"))[0] == 200
        assert post(srv, user("b"))[0] == 200
        status, headers, body = post(srv, user("c"))
        assert status == 429
        assert body["error"]["type"] == "tokens"
        assert headers["x-ratelimit-remaining-tokens"] == "0"
        big = user(" ".join(["many"] * 80))
        status, headers, _ = post(srv, big)
        assert status == 429
        assert headers["x-should-retry"] == "false"


def test_model_errors_map_to_status_codes():
    small = scripted("hi", context_window=10)
    with serve(small) as srv:
        status, _, body = post(srv, user("word " * 40))
    assert status == 400
    assert body["error"]["code"] == "context_length_exceeded"
    flaky = scripted("x", fail_on=[1])
    with serve(flaky) as srv:
        assert post(srv, user("a"))[0] == 429


# --- models and embeddings --------------------------------------


def test_models_endpoint():
    with serve(echo()) as srv:
        r = httpx.get(srv.base_url + "/models", headers=AUTH)
        ids = [m["id"] for m in r.json()["data"]]
        assert ids == ["larch-sim-1", "larch-embed-1"]
        r = httpx.get(srv.base_url + "/models/nope", headers=AUTH)
        assert r.status_code == 404
        r = httpx.get(srv.base_url + "/models")
        assert r.status_code == 401
        assert srv.calls == 0


def test_embeddings_float_base64_and_client():
    texts = ["tent care", "boot fitting"]
    with serve(echo()) as srv:
        body = {"model": "larch-embed-1", "input": texts}
        _, _, floats = post(srv, body, "/embeddings")
        as_b64 = {**body, "encoding_format": "base64"}
        _, _, b64 = post(srv, as_b64, "/embeddings")
        vec = floats["data"][0]["embedding"]
        raw = base64.b64decode(b64["data"][0]["embedding"])
        unpacked = struct.unpack(f"<{len(vec)}f", raw)
        diffs = [abs(a - b) for a, b in zip(vec, unpacked)]
        assert max(diffs) < 1e-6
        assert floats["usage"]["prompt_tokens"] > 0
        status, _, err = post(srv, {**body, "input": [[1, 2, 3]]},
                              "/embeddings")
        assert status == 400
        assert "check_embedding_ctx_length" in (
            err["error"]["message"])
        emb = OpenAIEmbeddings(
            model="larch-embed-1", api_key="larch",
            base_url=srv.base_url,
            check_embedding_ctx_length=False)
        docs = emb.embed_documents(texts)
        assert len(docs) == 2 and len(docs[0]) == len(vec)
        assert len(emb.embed_query("stove")) == len(vec)
        _, _, short = post(srv, {**body, "dimensions": 8},
                           "/embeddings")
        assert len(short["data"][0]["embedding"]) == 8


def test_openai_embeddings_default_needs_a_download(
        monkeypatch, tmp_path):
    """Documented limitation: by default OpenAIEmbeddings counts
    tokens with tiktoken, whose encoding file is downloaded on
    first use, and then sends token arrays, not text."""
    import tiktoken.load
    import tiktoken.registry

    wanted = []  # the downloads tiktoken asks for

    def blocked(url, *args, **kwargs):
        wanted.append(url)
        raise RuntimeError("blocked: tiktoken tried to download")

    # an empty cache and no network: the outcome is the same on
    # every machine, whether or not tiktoken files are cached
    monkeypatch.setattr(tiktoken.load, "read_file", blocked)
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    with serve(echo()) as srv:
        emb = OpenAIEmbeddings(model="larch-embed-1",
                               api_key="larch",
                               base_url=srv.base_url)
        with pytest.raises(RuntimeError, match="blocked"):
            emb.embed_documents(["tent"])
        assert srv.calls == 0  # it failed before any request
    assert len(wanted) == 1
    assert wanted[0].startswith("https://")
    assert wanted[0].endswith("cl100k_base.tiktoken")


# --- life cycle and determinism ---------------------------------


def _wire_threads(port):
    return [t for t in threading.enumerate()
            if t.name.startswith(f"larch-wire-{port}")]


def test_two_servers_and_clean_close():
    a, b = serve(echo()), serve(echo())
    try:
        assert a.port != b.port
        assert post(a, user("to a"))[0] == 200
        assert (a.calls, b.calls) == (1, 0)
        assert _wire_threads(a.port)
    finally:
        a.close()
        b.close()
    for srv in (a, b):
        assert not _wire_threads(srv.port)
        assert srv._httpd.socket.fileno() == -1
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", srv.port),
                                     timeout=2).close()
    a.close()  # closing twice is harmless


def test_same_requests_same_responses_in_process():
    def run():
        clock.reset()
        model = scripted(call("get_order", order_id="LL-1"),
                         "Done.")
        with serve(model) as srv:
            post(srv, user("Where is LL-1?"))
            sse(srv, {**user("Where is LL-1?"), "stream": True})
            return srv.responses

    first, second = run(), run()
    assert first == second


SCRIPT = """
import json
from larch.models import call, scripted
from larch.wire import serve
from langchain_openai import ChatOpenAI
m = scripted(call("get_order", order_id="LL-10423"), "Done.")
with serve(m) as srv:
    llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url, max_retries=0)
    llm.bind_tools([{"type": "function", "function": {
        "name": "get_order", "parameters": {"type": "object"}}}]
        ).invoke("Where is LL-10423?")
    list(llm.stream("And now?"))
    print(json.dumps(srv.responses, sort_keys=True))
"""


def test_fresh_processes_give_identical_responses():
    outs = [subprocess.run([sys.executable, "-c", SCRIPT],
                           capture_output=True, text=True,
                           timeout=120, check=True).stdout
            for _ in range(2)]
    assert outs[0] == outs[1]
    responses = json.loads(outs[0])
    assert responses[0]["choices"][0]["finish_reason"] == (
        "tool_calls")
    assert isinstance(responses[1], list)


def test_ai_message_round_trip_keeps_tool_names():
    seen = []

    def policy(turn):
        seen.append(turn.messages)
        return "ok"

    from larch.models import PolicyChatModel

    with serve(PolicyChatModel(policy=policy)) as srv:
        llm = client(srv, max_retries=0)
        llm.invoke([
            ("user", "Where is LL-1?"),
            AIMessage("", tool_calls=[{
                "name": "get_order", "args": {"order_id": "LL-1"},
                "id": "call_1"}]),
            {"role": "tool", "content": '{"status": "shipped"}',
             "tool_call_id": "call_1"},
        ])
    tool_message = seen[0][-1]
    assert tool_message.name == "get_order"
    assert tool_message.tool_call_id == "call_1"
    args = seen[0][1].tool_calls[0]["args"]
    assert args == {"order_id": "LL-1"}
