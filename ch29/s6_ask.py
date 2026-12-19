"""A carrier's tool that asks the customer, and the pause."""
import asyncio

import larch
from fastmcp import Context, FastMCP
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from larch.models import call, scripted
from mcp.types import (ElicitRequest, ElicitRequestFormParams,
                       InputRequiredResult)
from pydantic import BaseModel

from ch21.support_agent import build_agent

ASK = {"messages": [("user", "Can a driver collect my return?")]}
CFG = {"configurable": {"thread_id": "pickup-1"}}
carrier = FastMCP("pinecrest-parcel")
STARTS = []                                 # the server's own log


class Pickup(BaseModel):                    # what the form asks
    day: str
    floor: int


@carrier.tool
async def book_pickup(tracking: str, ctx: Context):
    """Send a driver to collect a parcel at the door."""
    STARTS.append(tracking)                 # runs every round
    answers = ctx.input_responses
    if not answers:                         # ask first, act later
        return InputRequiredResult(input_requests={
            "when": ElicitRequest(params=ElicitRequestFormParams(
                message="Which day, and which floor?",
                requested_schema=Pickup.model_json_schema()))})
    got = answers["when"]
    if got.action != "accept":              # decline or cancel
        return "No pickup booked."
    p = Pickup.model_validate(got.content)  # check the answer
    return f"Pickup of {tracking}: {p.day}, floor {p.floor}."


async def main() -> None:
    larch.reset()
    async with MCPAdapter(carrier) as adapter:  # in process
        tools = await adapter.list_tools()
    agent = build_agent(scripted(
        call("book_pickup", tracking="PP6268661555"), "Booked."),
        tools=tools, checkpointer=InMemorySaver())
    out = await agent.ainvoke(ASK, CFG, version="v2")
    ask = out.interrupts[0].value           # the run has paused
    req = ask["requests"][0]                # one question
    print(ask["type"], req["key"], req["mode"], req["message"])
    answer = {"action": "accept", "content": {"day": "Friday",
                                              "floor": 3}}
    out = await agent.ainvoke(Command(resume={"responses": {
        req["key"]: answer}}), CFG, version="v2")
    print(out.value["messages"][-2].text)
    print("book_pickup started", len(STARTS), "times")


asyncio.run(main())
