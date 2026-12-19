"""The HTTP side of larch.wire: a threaded server on 127.0.0.1.

Each request runs in its own thread. Model calls are taken one
at a time (so the virtual clock and scripted models see a fixed
order); waiting (real_delay, Fault.delay) happens outside that
lock, so concurrent clients really overlap. Every response
carries `Connection: close`, which lets `close()` finish without
waiting for idle keep-alive connections.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import socketserver
import threading
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer,
)
from typing import Any

from langchain_core.exceptions import (
    ContextOverflowError,
    ModelRateLimitError,
)

from larch import clock, tokens
from larch.wire import protocol as wp
from larch.wire.faults import Fault, RateLimiter

CHAT = "/v1/chat/completions"
EMBED = "/v1/embeddings"
EMBED_MODEL = "larch-embed-1"


class _Abort(Exception):
    """Stop handling a request and drop the connection."""


def _default_model() -> Any:
    """The simulator if it is installed, else the echo model."""
    from larch import models

    try:
        return models.get_model("sim")
    except ImportError:  # larch.sim is not there (yet)
        return models.echo()


def _hash_vector(text: str, dims: int = 256) -> list[float]:
    """Feature hashing of words and trigrams, unit length."""
    vec = [0.0] * dims
    found = re.findall(r"[a-z0-9]+", text.lower())
    grams = [w[i:i + 3] for w in found for i in range(len(w) - 2)]
    for feature in found + grams:
        h = hashlib.sha256(feature.encode("utf-8")).digest()
        sign = 1.0 if h[4] & 1 else -1.0
        vec[int.from_bytes(h[:4], "big") % dims] += sign
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class _HashEmbedder:
    """Fallback embeddings while `larch.embed` is missing."""

    def embed_documents(
        self, texts: list[str]
    ) -> list[list[float]]:
        return [_hash_vector(t) for t in texts]


def _default_embeddings() -> Any:
    try:
        from larch.embed import LsaEmbeddings

        return LsaEmbeddings.for_handbook()
    except Exception:  # not built yet, or no handbook data
        pass
    try:
        from larch.embed import HashEmbeddings

        return HashEmbeddings()
    except Exception:
        return _HashEmbedder()


class WireServer:
    """A running endpoint; use it in `with` or call close()."""

    def __init__(
        self,
        model: Any = None,
        port: int = 0,
        faults: Any = (),
        rpm: int | None = None,
        tpm: int | None = None,
        real_delay: float = 0.0,
    ) -> None:
        self._is_default = model is None
        self.model = model if model is not None else (
            _default_model())
        self.faults: list[Fault] = list(faults)
        self.real_delay = real_delay  # real s per virtual s
        scale = real_delay or clock.SCALE
        self.limiter = (RateLimiter(rpm, tpm, scale)
                        if rpm or tpm else None)
        self.requests: list[dict[str, Any]] = []
        self.responses: list[Any] = []
        self.log: list[str] = []
        self._embeddings: Any = None
        self._seeded: dict[int, Any] = {}
        self._lock = threading.Lock()   # lists and counters
        self._model_lock = threading.Lock()  # one call at a time
        self._stop = threading.Event()
        self._threads: set[threading.Thread] = set()
        self._socks: set[socket.socket] = set()
        self._closed = False
        self._httpd = _HTTPServer(("127.0.0.1", port), self)
        self.port: int = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"larch-wire-{self.port}", daemon=True)
        self._thread.start()

    # --- public -------------------------------------------------

    @property
    def calls(self) -> int:
        """Requests received on the model endpoints so far."""
        return len(self.requests)

    @property
    def embeddings(self) -> Any:
        """The embedding model behind /v1/embeddings."""
        if self._embeddings is None:
            self._embeddings = _default_embeddings()
        return self._embeddings

    def close(self) -> None:
        """Stop serving; wait for every thread and socket."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()  # wakes up delayed answers
        self._httpd.shutdown()
        self._httpd.server_close()
        with self._lock:
            socks = list(self._socks)
            threads = list(self._threads)
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for t in threads:
            t.join(timeout=5)
        self._thread.join(timeout=5)

    def __enter__(self) -> WireServer:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return (f"WireServer({self.base_url}, {state}, "
                f"calls={self.calls})")

    # --- bookkeeping --------------------------------------------

    def _record(self, raw: bytes) -> tuple[int, Any]:
        """Number a request and keep its body."""
        try:
            text = raw.decode("utf-8")
            body = json.loads(text) if raw else None
        except (ValueError, UnicodeDecodeError):
            body = None
        kept = body if isinstance(body, dict) else {
            "invalid_body": raw[:200].decode("utf-8", "replace")}
        with self._lock:
            self.requests.append(kept)
            self.responses.append(None)
            return len(self.requests), body

    def _answered(self, n: int | None, path: str, status: int,
                  sent: Any) -> None:
        with self._lock:
            if n is not None:
                self.responses[n - 1] = sent
            tag = f"#{n}" if n is not None else "-"
            self.log.append(f"{tag} {path} {status}")

    def _wait(self, real_seconds: float) -> None:
        """Wait for real; raise _Abort if the server closes."""
        if real_seconds > 0 and self._stop.wait(real_seconds):
            raise _Abort()

    # --- the model ----------------------------------------------

    def _brain(self, seed: Any) -> Any:
        """The model, or a copy with the requested seed."""
        model = self.model
        if seed is None or (
                not self._is_default
                and getattr(model, "seed", seed) == seed):
            return model
        if seed not in self._seeded:
            try:
                if self._is_default:  # a seed turns errors on
                    from larch.models import get_model
                    self._seeded[seed] = get_model(
                        "sim", seed=seed)
                else:
                    self._seeded[seed] = model.model_copy(
                        update={"seed": seed})
            except Exception:  # not a pydantic model with a seed
                return model
        return self._seeded[seed]

    def _ask(self, messages: list[Any], body: dict[str, Any],
             prompt: int) -> wp.Reply:
        """Call the model once; return the wire-ready reply."""
        model = self._brain(body.get("seed"))
        runnable = model
        if body.get("tools"):
            options = {k: body[k] for k in (
                "tool_choice", "parallel_tool_calls")
                if body.get(k) is not None}
            try:
                runnable = model.bind_tools(body["tools"],
                                            **options)
            except NotImplementedError:
                pass  # this model cannot use tools
        fmt = body.get("response_format")
        if fmt and fmt.get("type") != "text":
            runnable = runnable.bind(response_format=fmt)
        stop = body.get("stop")
        stop = [stop] if isinstance(stop, str) else stop
        try:
            message = runnable.invoke(messages, stop=stop)
        except ContextOverflowError as err:
            # the wording langchain-openai looks for (its check
            # of the error code no longer sees the code)
            text = ("Input tokens exceed the configured limit. "
                    + str(err))
            raise wp.WireError(
                400, text, code="context_length_exceeded",
                param="messages") from err
        except ModelRateLimitError as err:
            raise wp.WireError(
                429, str(err), kind="requests",
                code="rate_limit_exceeded") from err
        except Exception as err:
            raise wp.WireError(
                500, "the model behind this server failed: "
                f"{type(err).__name__}: {err}",
                kind="server_error") from err
        return wp.make_reply(message, body, prompt)

    def _pace(self, chunks: list[dict[str, Any]]) -> list[float]:
        """Virtual seconds before each chunk of a stream."""
        first = getattr(self.model, "first_token_delay", 0.4)
        speed = getattr(self.model, "tokens_per_second", 60) or 60
        out = []
        for i, c in enumerate(chunks):
            if i == 0:
                out.append(first)
                continue
            delta = (c["choices"] or [{}])[0].get("delta", {})
            text = delta.get("content") or delta.get(
                "reasoning_content") or ""
            for call in delta.get("tool_calls") or []:
                text += call["function"].get("arguments", "")
            out.append(tokens.count(text) / speed)
        return out


class _HTTPServer(ThreadingHTTPServer):
    """Names, tracks and lets go of its request threads."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, address: tuple[str, int],
                 wire: WireServer) -> None:
        self.wire = wire
        super().__init__(address, _Handler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind looks up the host name, which
        # can take seconds on some networks; we know it already.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = (
            self.server_address[:2])

    def process_request(self, request: Any,
                        client_address: Any) -> None:
        name = f"larch-wire-{self.server_address[1]}-request"
        t = threading.Thread(
            target=self._run, args=(request, client_address),
            name=name, daemon=True)
        with self.wire._lock:
            self.wire._threads.add(t)
            self.wire._socks.add(request)
        t.start()

    def _run(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            with self.wire._lock:
                self.wire._threads.discard(
                    threading.current_thread())
                self.wire._socks.discard(request)


class _Handler(BaseHTTPRequestHandler):
    """One HTTP request: route it, answer it, close."""

    protocol_version = "HTTP/1.1"
    server_version = "larch-wire/1.0"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the console quiet (see WireServer.log)."""

    def version_string(self) -> str:
        return self.server_version

    @property
    def wire(self) -> WireServer:
        return self.server.wire  # type: ignore[attr-defined]

    # --- routing ------------------------------------------------

    def do_GET(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        try:
            self._auth()
            names = [str(getattr(self.wire.model, "model_name",
                                 "larch-sim-1")), EMBED_MODEL]
            if path == "/v1/models":
                body = {"object": "list",
                        "data": [wp.model_card(m) for m in names]}
            elif path.startswith("/v1/models/"):
                name = path[len("/v1/models/"):]
                if name not in names:
                    raise wp.WireError(
                        404, f"no model named {name!r} here",
                        code="model_not_found")
                body = wp.model_card(name)
            else:
                raise self._unknown("GET")
            self._send_json(None, 200, body)
        except wp.WireError as err:
            self._send_error(None, err)

    def do_POST(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        raw = self._read_body()
        if path not in (CHAT, EMBED):
            self._send_error(None, self._unknown("POST"))
            return
        n, body = self.wire._record(raw)
        try:
            if path == CHAT:
                self._chat(n, body)
            else:
                self._embed(n, body)
        except wp.WireError as err:
            self._send_error(n, err)
        except (_Abort, OSError):
            self.close_connection = True  # dropped on purpose

    def _other(self) -> None:
        self._read_body()
        self._send_error(None, self._unknown(self.command))

    do_PUT = do_DELETE = do_PATCH = _other

    def _unknown(self, method: str) -> wp.WireError:
        hint = ""
        if self.path.startswith("/v1/responses"):
            hint = (" This server speaks Chat Completions only: "
                    "create ChatOpenAI(..., use_responses_api="
                    "False).")
        return wp.WireError(
            404, f"Unknown request URL: {method} {self.path}."
            + hint, code="unknown_url")

    # --- the endpoints ------------------------------------------

    def _start(self, n: int, body: Any) -> list[Fault]:
        """Common first steps: key, faults, JSON body."""
        self._auth()
        faults = [f for f in self.wire.faults if f.at == n]
        for f in faults:
            if f.delay:
                clock.advance(f.delay)
                self.wire._wait(f.delay)
        for f in faults:
            if f.status:
                raise f.error()
        if body is None:
            raise wp.bad("could not parse the JSON body")
        return faults

    def _chat(self, n: int, body: Any) -> None:
        faults = self._start(n, body)
        wp.check_chat(body)
        messages = wp.to_messages(body["messages"])
        prompt = tokens.count_messages(messages,
                                       body.get("tools"))
        limiter = self.wire.limiter
        entry = limiter.admit(prompt) if limiter else None
        when = wp.created()
        with self.wire._model_lock:
            start = clock.elapsed()
            reply = self.wire._ask(messages, body, prompt)
            latency = clock.elapsed() - start
        if entry is not None:
            entry[1] += reply.completion_tokens
        headers = limiter.headers() if limiter else {}
        rid, model = wp.response_id(n, body), body["model"]
        cut = next((f.cut_stream_after for f in faults
                    if f.cut_stream_after is not None), None)
        broken = any(f.malformed for f in faults)
        if body.get("stream"):
            usage = bool((body.get("stream_options") or {}).get(
                "include_usage"))
            chunks = wp.stream_chunks(rid, when, model, reply,
                                      usage)
            self._send_stream(n, chunks, headers, cut, broken)
            return
        self.wire._wait(self.wire.real_delay * latency)
        out = wp.completion_body(rid, when, model, reply)
        self._send_json(n, 200, out, headers, cut is not None,
                        broken)

    def _embed(self, n: int, body: Any) -> None:
        faults = self._start(n, body)
        texts = wp.embedding_inputs(body)
        need = sum(tokens.count(t) for t in texts)
        limiter = self.wire.limiter
        if limiter:
            limiter.admit(need)
        with self.wire._model_lock:
            vectors = self.wire.embeddings.embed_documents(texts)
        dims = body.get("dimensions")
        if dims is not None:
            if type(dims) is not int or not (
                    0 < dims <= len(vectors[0])):
                raise wp.bad("'dimensions' must be between 1 and "
                             f"{len(vectors[0])}", "dimensions")
            vectors = [_unit(v[:dims]) for v in vectors]
        out = wp.embeddings_body(
            vectors, body["model"],
            body.get("encoding_format") or "float", need)
        headers = limiter.headers() if limiter else {}
        self._send_json(n, 200, out, headers,
                        any(f.cut_stream_after for f in faults),
                        any(f.malformed for f in faults))

    # --- reading and writing ------------------------------------

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length > 0 else b""

    def _auth(self) -> None:
        value = self.headers.get("Authorization", "")
        key = value[7:].strip()
        if not value.startswith("Bearer ") or not key:
            raise wp.WireError(
                401, "No API key: send the header "
                "'Authorization: Bearer <key>' (any key works "
                "here).", code="invalid_api_key")

    def _head(self, status: int, kind: str, n: int | None,
              headers: dict[str, str]) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        if n is not None:
            self.send_header("x-request-id", f"req_larch_{n:06d}")
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Connection", "close")

    def _send_json(self, n: int | None, status: int, obj: Any,
                   headers: dict[str, str] | None = None,
                   cut: bool = False,
                   broken: bool = False) -> None:
        data = json.dumps(obj).encode("utf-8")
        sent: Any = obj
        if broken:  # valid start, missing end: not JSON
            data = data[:max(1, len(data) - 9)]
            sent = data.decode("utf-8")
        self._head(status, "application/json", n, headers or {})
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if cut:  # promise the whole body, send half, hang up
            data = data[:len(data) // 2]
            sent = data.decode("utf-8", "replace")
            self.close_connection = True
        # record first: the client may act before write() returns
        self.wire._answered(n, self.path, status, sent)
        self.wfile.write(data)
        self.wfile.flush()

    def _send_error(self, n: int | None,
                    err: wp.WireError) -> None:
        headers = dict(err.headers)
        try:
            self._send_json(n, err.status, err.body(), headers)
        except OSError:
            self.close_connection = True

    def _send_stream(self, n: int, chunks: list[dict[str, Any]],
                     headers: dict[str, str], cut: int | None,
                     broken: bool) -> None:
        self._head(200, "text/event-stream", n, headers)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        sent: list[Any] = []  # grows as chunks go out
        self.wire._answered(n, self.path, 200, sent)
        pace = self.wire._pace(chunks)
        for i, chunk in enumerate(chunks):
            if cut is not None and i >= cut:
                self.close_connection = True
                return  # no last chunk: the client sees a cut
            self.wire._wait(self.wire.real_delay * pace[i])
            text = json.dumps(chunk)
            if broken and i == 1:
                text = text[:len(text) // 2]
            sent.append(text if broken and i == 1 else chunk)
            self._write_chunk(f"data: {text}\n\n")
        self._write_chunk("data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _write_chunk(self, text: str) -> None:
        data = text.encode("utf-8")
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
        self.wfile.write(data + b"\r\n")
        self.wfile.flush()


def _unit(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def serve(
    model: Any = None,
    port: int = 0,
    faults: Any = (),
    rpm: int | None = None,
    tpm: int | None = None,
    real_delay: float = 0.0,
) -> WireServer:
    """Start a local chat endpoint; return the running server.

    model:      the LangChain chat model that answers (default:
                larch.models.get_model("sim"))
    port:       0 picks a free port
    faults:     Fault(...) objects for numbered requests
    rpm, tpm:   requests and tokens allowed per virtual minute
    real_delay: real seconds to wait per virtual second of model
                time (0 answers at once; 1.0 is real time)
    """
    return WireServer(model, port=port, faults=faults, rpm=rpm,
                      tpm=tpm, real_delay=real_delay)
