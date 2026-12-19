"""The same agent on Postgres (not run: no database server here)."""
import os

from langgraph.checkpoint.postgres import PostgresSaver
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent
from ch25.turns import LOOKUP, TURNS, ask

DB_URI = os.environ["DATABASE_URL"]     # postgresql://...
with PostgresSaver.from_conn_string(DB_URI) as saver:
    saver.setup()                       # once: tables, migrations
    agent = build_agent(tools=make_tools(names=LOOKUP),
                        checkpointer=saver)
    ask(agent, TURNS[-1], {"configurable": {"thread_id": "m-1"}})
