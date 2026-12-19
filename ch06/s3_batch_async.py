"""batch at two concurrency limits, then async, over real HTTP."""
import asyncio
import time

import larch
from langchain_openai import ChatOpenAI
from larch import shop, wire
from larch.models import echo

larch.reset()
tickets = [t["body"] for t in shop.default().query(
    "SELECT body FROM tickets ORDER BY ticket_id LIMIT 8")]
with wire.serve(echo(), port=21060, real_delay=0.25) as srv:
    llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url, timeout=30)
    for n in (1, 8):
        start = time.perf_counter()
        llm.batch(tickets, config={"max_concurrency": n})
        print(f"8 tickets, max_concurrency={n}: "
              f"{time.perf_counter() - start:.1f} s")

    async def ask_all():                        # the async twins
        return await asyncio.gather(*map(llm.ainvoke, tickets))
    start = time.perf_counter()
    replies = asyncio.run(ask_all())
    print(f"asyncio.gather of {len(replies)} ainvoke calls: "
          f"{time.perf_counter() - start:.1f} s")
