"""A heartbeat on the event loop, and a call that blocks it."""
import asyncio
import time


async def main() -> None:
    ticks = []

    async def heartbeat():             # other customers' work
        while True:
            await asyncio.sleep(0.05)
            ticks.append(1)

    beat = asyncio.create_task(heartbeat())
    time.sleep(0.5)                    # a blocking call
    print("time.sleep:        ", len(ticks), "ticks in 0.5 s")
    ticks.clear()
    await asyncio.to_thread(time.sleep, 0.5)    # in a thread
    print("asyncio.to_thread: ", len(ticks), "ticks in 0.5 s")
    beat.cancel()


asyncio.run(main())
