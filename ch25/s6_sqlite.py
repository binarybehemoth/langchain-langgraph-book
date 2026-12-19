"""Maya's thread in a SQLite file, continued by a new process."""
import subprocess
import sys

import larch
from langgraph.checkpoint.sqlite import SqliteSaver
from larch import shop
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent
from ch25.turns import LOOKUP, TURNS, ask

DB = shop.cache_dir() / "ch25-threads.sqlite"
MAYA = {"configurable": {"thread_id": "maya-1"}}
first = len(sys.argv) == 1              # else: after the restart

larch.reset()
if first:
    DB.unlink(missing_ok=True)          # a clean start
with SqliteSaver.from_conn_string(str(DB)) as saver:
    agent = build_agent(tools=make_tools(names=LOOKUP),
                        checkpointer=saver)
    for text in TURNS[:4] if first else TURNS[4:]:
        answer = ask(agent, text, MAYA)["messages"][-1].text
    count = len(list(saver.list(MAYA)))
print(count, "checkpoints,", DB.stat().st_size // 1024, "KB")
if first:                               # a new Python: a restart
    run = subprocess.run([sys.executable, __file__, "again"],
                         capture_output=True, text=True)
    print(run.stdout, end="")
else:
    print("after the restart:", answer)
