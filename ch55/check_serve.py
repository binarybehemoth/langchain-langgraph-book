"""Checks of ch55.serve.running (not printed in the book).

Run:  python check_serve.py   ->  four lines ending in "ok"
"""
import socket
import threading

import httpx
from fastapi import FastAPI

from ch55.serve import running

PORT = 21558
app = FastAPI()


@app.get("/ping")
async def ping() -> dict:
    return {"pong": True}


def port_is_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


before = threading.active_count()
with running(app, PORT) as url:
    assert url == f"http://127.0.0.1:{PORT}"
    assert httpx.get(url + "/ping").json() == {"pong": True}
    assert not port_is_free(PORT)
assert port_is_free(PORT), "port still taken after the block"
assert threading.active_count() == before, "server thread left"
print("serves, stops and frees the port: ok")

try:                                      # an error in the block
    with running(app, PORT) as url:
        raise KeyError("boom")
except KeyError:
    pass
assert port_is_free(PORT)
print("stops when the block raises: ok")

with socket.socket() as busy:             # someone else's port
    busy.bind(("127.0.0.1", PORT))
    busy.listen()
    try:
        with running(app, PORT):
            raise AssertionError("served a busy port")
    except RuntimeError as e:
        print(f"refuses a busy port ({e}): ok")
assert port_is_free(PORT)

with running(app, PORT, loop="asyncio:SelectorEventLoop") as url:
    assert httpx.get(url + "/ping").status_code == 200
print("passes uvicorn settings (loop=...): ok")
