"""Which key does a client send to a partner's server?"""
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from langgraph.pregel.remote import RemoteGraph
from langgraph_sdk import get_sync_client

FAKE = "lsv2_demo_not_a_real_key"    # made up for this listing
NAMES = ("LANGGRAPH_API_KEY", "LANGSMITH_API_KEY",
         "LANGCHAIN_API_KEY")
heard = []


class Partner(BaseHTTPRequestHandler):  # a stranger's server
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"] or 0))
        key = self.headers.get("x-api-key")
        heard.append(key[:8] + "..." if key == FAKE else
                     "another key" if key else "no key")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b"[]")

    def log_message(self, *args):    # keep the console quiet
        pass


server = HTTPServer(("127.0.0.1", 21489), Partner)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = "http://127.0.0.1:21489"
saved = {name: os.environ.pop(name) for name in NAMES
         if name in os.environ}     # your real keys stay hidden
try:
    os.environ["LANGSMITH_API_KEY"] = FAKE  # as if it were yours
    for label, client in (
            ("get_sync_client(url=url)",
             get_sync_client(url=url)),
            ("get_sync_client(url=url, api_key=None)",
             get_sync_client(url=url, api_key=None)),
            ('RemoteGraph("desk", url=url)',
             RemoteGraph("desk", url=url).sync_client)):
        client.assistants.search()
        print(f"{label:39} {heard[-1]}")
finally:
    server.shutdown()
    server.server_close()
    os.environ.pop("LANGSMITH_API_KEY", None)
    os.environ.update(saved)        # as it was before
