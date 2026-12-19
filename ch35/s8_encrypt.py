"""Encrypting checkpoints on SQLite with an AES key."""
import sqlite3

import larch
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from larch import shop

from ch35.flow import build

DB = shop.cache_dir() / "ch35-secret.sqlite"
DB.unlink(missing_ok=True)
LAST = ("SELECT type, checkpoint, metadata FROM checkpoints "
        "WHERE thread_id = ? ORDER BY checkpoint_id DESC")
larch.reset()
con = sqlite3.connect(DB, check_same_thread=False)
aes = EncryptedSerializer.from_pycryptodome_aes()   # key from env
for thread, serde in (("plain", None), ("aes", aes)):
    cfg = {"configurable": {"thread_id": thread}}
    build(SqliteSaver(con, serde=serde)).invoke(
        {"order_id": "LL-10877"}, cfg)
    kind, blob, meta = con.execute(LAST, (thread,)).fetchone()
    seen = b"LL-10877" in blob          # the raw bytes
    print(f"{thread:5} {kind:11} order id readable: {seen}")
print("metadata:", meta.decode())
wrong = EncryptedSerializer.from_pycryptodome_aes(key=b"k" * 32)
try:
    build(SqliteSaver(con, serde=wrong)).get_state(
        {"configurable": {"thread_id": "aes"}})
except ValueError as e:
    print(type(e).__name__, e)
con.close()
for f in DB.parent.glob(DB.name + "*"):
    f.unlink()
