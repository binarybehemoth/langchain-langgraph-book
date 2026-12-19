"""Stopping a stream from outside, and a deadline on a stream."""
import asyncio

import larch
from langchain_core.exceptions import ExpectedCancellation
from larch.models import echo

larch.reset()
ask = "Where is my order LL-12006? It was due on November 27."


async def show(pieces: list, two_read: asyncio.Event) -> None:
    async for chunk in echo().astream(ask):   # the chat window
        pieces.append(chunk.text)
        if len(pieces) == 2:
            two_read.set()
        await asyncio.sleep(0.05)             # drawing it


async def main() -> None:
    pieces, two_read = [], asyncio.Event()
    task = asyncio.create_task(show(pieces, two_read))
    await two_read.wait()                     # the tab closes
    task.cancel(msg=ExpectedCancellation("tab closed"))
    try:
        await task
    except asyncio.CancelledError as e:
        print(f"canceled after {len(pieces)} pieces:", e.args)


async def deadline() -> None:
    try:
        async with asyncio.timeout(0.2):
            await show([], asyncio.Event())
    except TimeoutError as e:
        print("deadline passed:", repr(e))


asyncio.run(main())
asyncio.run(deadline())
