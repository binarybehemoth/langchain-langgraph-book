"""Who may do what on the shop's Agent Server."""
from typing import Literal

import jwt
from langgraph_sdk import Auth
from pydantic import BaseModel, Field, ValidationError

KEY = "a sentence made up for this book, never a real key"
SERVER_KEYS = {"thread_id", "__event_streaming_v2"}  # added by it
auth = Auth()


@auth.authenticate
async def who(authorization: str | None) -> dict:
    """The caller from a signed token, as in 55.3."""
    token = (authorization or "").removeprefix("Bearer ")
    try:
        claims = jwt.decode(token, KEY, ["HS256"],
                            audience="support",
                            options={"require": ["exp", "sub"]})
    except jwt.InvalidTokenError:
        raise Auth.exceptions.HTTPException(401, "sign in again")
    return {"identity": claims["sub"],
            "permissions": [claims.get("role", "customer")]}


def staff(ctx) -> bool:
    return "supervisor" in ctx.permissions


@auth.on                            # whatever is not named below
async def staff_only(ctx, value):
    return staff(ctx)


@auth.on.threads.create
@auth.on.threads.read
@auth.on.threads.search
@auth.on.threads.delete
async def own_threads(ctx, value):
    if staff(ctx):
        return True
    mine = {"owner": ctx.user.identity}
    value.setdefault("metadata", {}).update(mine)   # a label
    return mine                                     # a filter


class Words(BaseModel, extra="forbid"):
    role: Literal["user"] = "user"
    type: Literal["human"] = "human"
    content: str = Field(max_length=4000)
    id: str | None = None


class Question(BaseModel, extra="forbid"):
    messages: list[Words] = Field(min_length=1, max_length=1)


def only_words(run: dict) -> bool:
    extras = (run.get("command"), run.get("webhook"),
              set(run.get("context") or {}) - SERVER_KEYS,
              run["config"]["configurable"].get("checkpoint_id"))
    try:
        Question.model_validate(run.get("input"))
    except ValidationError:
        return False
    return not any(extras)


@auth.on.threads.create_run
async def own_runs(ctx, value):
    if staff(ctx) or only_words(value["kwargs"]):
        return await own_threads(ctx, value)
    return False


@auth.on.assistants.read
@auth.on.assistants.search
async def public_assistants(ctx, value):
    return True if staff(ctx) else {"public": True}
