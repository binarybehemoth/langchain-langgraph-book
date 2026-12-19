"""The event API on an agent in LangGraph 1.3, old and new."""
import asyncio
import warnings
from collections import Counter
from textwrap import fill

from ch12.s3_agent import ASK, build_agent

with warnings.catch_warnings(record=True) as caught:
    run = build_agent().stream_events(ASK, version="v3")
print(type(run).__name__, "|", caught[0].category.__name__)
print(fill(str(caught[0].message), 66))


async def callback_events() -> Counter:
    stream = build_agent().astream_events(ASK, version="v2")
    return Counter([event["event"] async for event in stream])


events = asyncio.run(callback_events())
print(f"astream_events(v2): {events.total()} events, "
      f"{events['on_chat_model_stream']} of them tokens")
