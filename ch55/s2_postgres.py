"""The lifespan of service.py on Postgres (not run for the book:
it needs a Postgres server). Apply the tables once per release
with `await saver.setup()` (35.7), not at every start."""
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from ch34 import agent_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncConnectionPool(
            os.environ["DATABASE_URI"], open=False, max_size=20,
            kwargs={"autocommit": True, "prepare_threshold": 0,
                    "row_factory": dict_row}) as pool:
        app.state.graph = agent_graph.build(
            review=("refund_order",),
            checkpointer=AsyncPostgresSaver(pool))
        yield                     # a connection per saver call


app = FastAPI(lifespan=lifespan)  # and the routes of service.py

if __name__ == "__main__":        # psycopg refuses uvicorn's
    uvicorn.run(app, port=21550,  # default loop on Windows
                loop="asyncio:SelectorEventLoop")
