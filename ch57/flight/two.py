"""Two steps with effects: pay, then a slow mail."""
import asyncio
from pathlib import Path

from langgraph.graph import START, MessagesState, StateGraph

EFFECTS = Path(__file__).with_name("effects.txt")


def note(word: str) -> None:
    with EFFECTS.open("a") as file:
        file.write(word + "\n")


async def pay(state: MessagesState) -> dict:
    await asyncio.to_thread(note, "pay")
    return {}


async def mail(state: MessagesState) -> dict:
    await asyncio.to_thread(note, "mail")
    await asyncio.sleep(4)                  # a slow mail server
    await asyncio.to_thread(note, "sent")
    return {}


graph = StateGraph(MessagesState).add_node(pay).add_node(mail)
graph = graph.add_edge(START, "pay").add_edge("pay", "mail")
graph = graph.compile()
