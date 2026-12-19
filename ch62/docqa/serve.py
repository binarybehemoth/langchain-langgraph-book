"""The answering graph as a service that streams its progress.

Start it with:  uvicorn ch62.docqa.serve:app --port 21620
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from ch62.docqa.graph import build

MODEL = None              # None: get_model(); listings seed it
NOW = time.monotonic      # listings use larch's virtual clock
STAGES = {"retrieve": "searching", "write": "writing",
          "check": "checking"}
FINAL = ("accept", "abstain")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = build(MODEL)        # compiled once, shared
    yield


app = FastAPI(title="Answers with citations", lifespan=lifespan)


class Question(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.post("/ask", response_class=EventSourceResponse)
async def ask(body: Question):
    start, writes = NOW(), 0
    try:
        async for part in app.state.graph.astream(
                {"question": body.text}, stream_mode="tasks",
                version="v2"):
            task, after = part["data"], round(NOW() - start, 2)
            name = task["name"]
            if "input" in task and name in STAGES:   # it starts
                writes += name == "write"
                again = name == "write" and writes > 1
                stage = "writing again" if again else STAGES[name]
                yield ServerSentEvent(event="stage", data={
                    "stage": stage, "after": after})
            elif "result" in task and name in FINAL:
                yield ServerSentEvent(event="answer", data={
                    **task["result"], "after": after})
    except Exception:
        logging.exception("question failed")   # details stay here
        yield ServerSentEvent(event="failed", data={
            "message": "Something went wrong. Please try again."})
