"""One run per thread: what happens to a second message."""
import asyncio
from collections import defaultdict

from fastapi import HTTPException
from langchain_core.messages import ToolMessage

STRATEGIES = ("reject", "enqueue", "interrupt", "rollback")


def unanswered(messages: list) -> list[ToolMessage]:
    """An error result for each call a canceled run left open:
    the providers refuse a history with an open call (7.6.1)."""
    last = messages[-1] if messages else None
    calls = getattr(last, "tool_calls", None) or []
    return [ToolMessage("Canceled: the customer wrote again.",
                        tool_call_id=c["id"], status="error")
            for c in calls]


class Runs:
    """Starts runs; `strategy` says what to do with a message
    that comes while its thread is busy. One process only."""

    def __init__(self, graph) -> None:
        self.graph = graph
        self.turn = defaultdict(asyncio.Lock)  # one run a thread
        self.task: dict[str, asyncio.Task] = {}
        self.before: dict[str, dict] = {}      # where a run began

    async def start(self, thread: dict, text: str,
                    strategy: str = "enqueue"):
        key = thread["configurable"]["thread_id"]
        busy, origin = self.turn[key].locked(), thread
        if busy and strategy == "reject":
            raise HTTPException(409, "a run is in progress")
        if busy and strategy in ("interrupt", "rollback"):
            self.task[key].cancel()
        async with self.turn[key]:            # enqueue waits here
            if busy and strategy == "rollback":
                origin = await self.undo(key)
            state = await self.graph.aget_state(origin)
            self.before[key] = state.config
            fixes = unanswered(state.values.get("messages", []))
            task = self.task[key] = asyncio.create_task(
                self.graph.ainvoke(
                    {"messages": [*fixes, ("user", text)]},
                    origin, version="v2"))
            await asyncio.wait([task])
            return None if task.cancelled() else task.result()

    async def undo(self, key: str) -> dict:
        """Where to start instead: the checkpoint before the
        canceled run (a fork), or no thread at all."""
        origin = self.before[key]
        if "checkpoint_id" not in origin["configurable"]:
            await self.graph.checkpointer.adelete_thread(key)
        return origin
