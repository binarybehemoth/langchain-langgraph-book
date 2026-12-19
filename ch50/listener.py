"""A stand-in for a tracing service: it keeps what arrives."""
import contextlib
import threading
from http.server import BaseHTTPRequestHandler as Handler
from http.server import ThreadingHTTPServer


class Listener(Handler):
    got: list = []                    # (path, headers, body)

    def do_GET(self):                 # the client asks for /info
        self.answer()

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(size)
        self.got.append((self.path, dict(self.headers), body))
        self.answer()

    def answer(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):     # keep the console quiet
        pass


@contextlib.contextmanager
def listen(port):
    """Serve on 127.0.0.1:port until the with-block ends."""
    server = ThreadingHTTPServer(("127.0.0.1", port), Listener)
    threading.Thread(target=server.serve_forever).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
