"""The shop agent as a web service: Chapter 55.

Start it with:  uvicorn ch55.service:app --port 21550
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import jwt
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import (HTTPAuthorizationCredentials,
                              HTTPBearer)
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from ch34 import agent_graph

KEY = "made up for the book: use 32 or more random bytes"
DB = "threads.sqlite"             # the listings set a temp file


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncSqliteSaver.from_conn_string(DB) as saver:
        app.state.graph = agent_graph.build(
            review=("refund_order",), checkpointer=saver)
        yield                     # the service runs here


app = FastAPI(title="Shop assistant", lifespan=lifespan)


class User(BaseModel):
    id: str
    role: str = "customer"


def who(token: Annotated[HTTPAuthorizationCredentials,
                         Depends(HTTPBearer())]) -> User:
    try:
        claims = jwt.decode(
            token.credentials, KEY, ["HS256"], audience="support",
            options={"require": ["exp", "sub"]})
    except jwt.InvalidTokenError:
        raise HTTPException(401, "sign in again") from None
    return User(id=claims["sub"],
                role=claims.get("role", "customer"))


def own_thread(tid: str, user: Annotated[User, Depends(who)]
               ) -> dict:
    return {"configurable": {"thread_id": f"{user.id}/{tid}"}}


Thread = Annotated[dict, Depends(own_thread)]


class Review(BaseModel):
    approved: bool
    note: str = ""


async def ready(thread: Thread) -> dict:
    """Refuse a new message while a request waits (27.3)."""
    if (await app.state.graph.aget_state(thread)).interrupts:
        raise HTTPException(409, "waiting for an approval")
    return thread


Ready = Annotated[dict, Depends(ready)]


@app.post("/reviews/{owner}/{tid}")
async def review(owner: str, tid: str, body: Review,
                 user: Annotated[User, Depends(who)]) -> dict:
    if user.role != "supervisor":
        raise HTTPException(403, "supervisors only")
    thread = {"configurable": {"thread_id": f"{owner}/{tid}"}}
    graph = app.state.graph
    if not (await graph.aget_state(thread)).interrupts:
        raise HTTPException(409, "nothing waits here")
    return outcome(await graph.ainvoke(
        Command(resume=body.model_dump()), thread, version="v2"))


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


def outcome(out) -> dict:
    """What a client may know of a finished or paused run."""
    if out.interrupts:
        return {"status": "waiting",
                "ask": out.interrupts[0].value}
    return {"status": "done",
            "answer": out.value["messages"][-1].text}


@app.post("/threads/{tid}/runs/wait")
async def run(body: Message, thread: Ready) -> dict:
    ask = {"messages": [("user", body.text)]}
    return outcome(await app.state.graph.ainvoke(
        ask, thread, version="v2"))


@app.post("/threads/{tid}/runs/stream",
          response_class=EventSourceResponse)
async def stream(body: Message, thread: Ready):
    ask = {"messages": [("user", body.text)]}
    modes = ["messages", "tools", "updates"]
    try:
        async for part in app.state.graph.astream(
                ask, thread, stream_mode=modes, version="v2"):
            for name, data in events(part):
                yield ServerSentEvent(event=name, data=data)
    except Exception:
        logging.exception("run failed")   # details stay here
        yield ServerSentEvent(event="failed", data={
            "message": "Something went wrong. Please try again."})
    yield ServerSentEvent(event="done", data={})


def events(part: dict):
    """Only what the page shows; never the state itself."""
    kind, data = part["type"], part["data"]
    if kind == "messages":
        if isinstance(data[0], AIMessageChunk) and data[0].text:
            yield "token", {"text": data[0].text}
    elif kind == "tools" and data["event"] == "tool-started":
        yield "tool", {"name": data["tool_name"]}
    elif kind == "updates" and "__interrupt__" in data:
        yield "approval", data["__interrupt__"][0].value


def sign(user: str, role: str = "customer") -> str:
    """A token as the shop's sign-in page would issue it."""
    claims = {"sub": user, "role": role, "aud": "support",
              "exp": int(time.time()) + 3600}
    return jwt.encode(claims, KEY, "HS256")
