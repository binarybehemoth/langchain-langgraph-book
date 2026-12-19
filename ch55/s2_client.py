"""A browser's view of the service: stream, pause, approval."""
import importlib.metadata as meta
import tempfile
from pathlib import Path

import httpx
import larch

from ch55 import service
from ch55.serve import running

print(*(f"{name} {meta.version(name)}" for name in (
    "fastapi", "uvicorn", "PyJWT", "httpx")))


def as_user(name: str, role: str = "customer") -> dict:
    """Headers of a signed-in user (the token is made up here)."""
    return {"Authorization": f"Bearer {service.sign(name, role)}"}


STOVE = ("I am maya.ortiz@fernmail.example. The Spark 2 stove in"
         " LL-10423 arrived dented. Please refund it.")
larch.reset()
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    service.DB = str(Path(d) / "threads.sqlite")
    with running(service.app, 21550) as url, httpx.Client(
            base_url=url, timeout=30) as http:
        with http.stream("POST", "/threads/t1/runs/stream",
                         json={"text": STOVE},
                         headers=as_user("maya")) as reply:
            kind = reply.headers["content-type"]
            print(reply.status_code, kind)
            for line in reply.iter_lines():
                if line:                    # blank: end of event
                    print(" ", line[:64])
        reply = http.post("/threads/t1/runs/stream",
                          json={"text": "Hello? Any news?"},
                          headers=as_user("maya"))
        print("maya writes again:", reply.status_code,
              reply.json()["detail"])
        for name, role in [("maya", "customer"),
                           ("ST-03", "supervisor")] * 2:
            reply = http.post("/reviews/maya/t1",
                              json={"approved": True},
                              headers=as_user(name, role))
            body = reply.json()
            print(name, reply.status_code,
                  (body.get("detail") or body["answer"])[:50])
