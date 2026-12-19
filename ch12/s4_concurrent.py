"""Eight questions: awaited one by one, gathered, and batched."""
import asyncio
import time

import larch
from langchain_openai import ChatOpenAI
from larch import wire
from larch.models import echo


async def timed(label: str, work) -> None:
    start = time.perf_counter()
    await work
    print(f"{label:20}{time.perf_counter() - start:.1f} s")


async def main(llm: ChatOpenAI) -> None:
    asks = ["Where is my order LL-12006?"] * 8

    async def one_by_one():
        return [await llm.ainvoke(q) for q in asks]
    await timed("await in a loop", one_by_one())
    await timed("asyncio.gather",
                asyncio.gather(*map(llm.ainvoke, asks)))
    await timed("abatch, at most 4",
                llm.abatch(asks, config={"max_concurrency": 4}))


larch.reset()
with wire.serve(echo(), port=21121, real_delay=0.5) as srv:
    llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url)
    asyncio.run(main(llm))
