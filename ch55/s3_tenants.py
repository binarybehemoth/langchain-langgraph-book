"""Two customers, one thread name: the owner is in the key.

Maya asks about LL-10423 on thread t1; then "Which order did I
ask about?" goes to t1 as Maya, as Jonah, with a token signed by
a key the shop never issued (made up here), and with no token.
Last, the thread ids in the SQLite file. TestClient inside a
`with` block runs the lifespan; no port is opened.
"""
import sqlite3
import tempfile
from pathlib import Path

import jwt
import larch
from fastapi.testclient import TestClient

from ch55 import service

larch.reset()
FORGED = jwt.encode(
    {"sub": "maya", "aud": "support", "exp": 2**31},
    "a key the shop never issued, 32 bytes or more", "HS256")
QUESTION = "Which order did I ask about?"
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    service.DB = str(Path(d) / "threads.sqlite")
    with TestClient(service.app) as http:    # runs the lifespan
        def ask(text: str, token: str | None) -> str:
            head = ({"Authorization": f"Bearer {token}"}
                    if token else {})
            reply = http.post("/threads/t1/runs/wait",
                              json={"text": text}, headers=head)
            body = reply.json()
            said = body.get("answer") or body["detail"]
            return f"{reply.status_code} {said}"

        ask("I am maya.ortiz@fernmail.example. Where is my order "
            "LL-10423?", service.sign("maya"))
        for name in ("maya", "jonah"):
            print(name, ask(QUESTION, service.sign(name)))
        print("forged", ask(QUESTION, FORGED))
        print("none", ask(QUESTION, None))
    db = sqlite3.connect(service.DB)
    print(db.execute("select distinct thread_id from checkpoints"
                     " order by 1").fetchall())
    db.close()
