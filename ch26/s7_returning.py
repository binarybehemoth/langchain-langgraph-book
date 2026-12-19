"""Maya returns nine days later: a new thread, a new process."""
import subprocess
import sys

import larch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.sqlite import SqliteStore
from larch import shop
from larch.models import scripted

from ch21.support_agent import build_agent
from ch26.memory import Customer, Memory
from ch26.visits import DAY_1, FACTS

DB = shop.cache_dir() / "ch26-memory.sqlite"
later = "later" in sys.argv                 # the second process
larch.reset()
if later:                                   # nine days later
    larch.clock.advance(9 * 86_400)
    turns = [(who, "Where is my order?") for who in ("1", "2")]
else:
    DB.unlink(missing_ok=True)              # a clean start
    turns = [("1", DAY_1)]
memory = Memory(scripted({} if later else FACTS, loop=True))
with SqliteStore.from_conn_string(str(DB)) as store:
    store.setup()                           # creates the tables
    agent = build_agent(middleware=[memory], store=store,
                        checkpointer=InMemorySaver(),
                        context_schema=Customer)
    for who, text in turns:
        thread = f"{larch.clock.today()}-{who}"   # a new thread
        out = agent.invoke(
            {"messages": [("user", text)]},
            {"configurable": {"thread_id": thread}},
            context=Customer(who))
        first = out["messages"][1].usage_metadata["input_tokens"]
        print(f"{thread}, first call {first:,} tokens:\n  ",
              out["messages"][-1].text[:60])
    for job in memory.pending:
        job.result()                        # wait for the writes
    profile = store.get(("customers", "1"), "profile").value
    print(f"process {1 + later}, profile:", *profile.values())
if not later:                               # a new Python process
    run = subprocess.run([sys.executable, __file__, "later"],
                         capture_output=True, text=True)
    print(run.stdout, end="")
