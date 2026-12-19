"""The carrier's agent as a tool of the shop assistant (A2A)."""
import uuid

import httpx
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import task
from langgraph.types import Command, interrupt
from langgraph_sdk import get_sync_client

from ch21.support_agent import build_agent
from ch47.local_server import local_server
from larch.models import call, scripted

WAITING = "TASK_STATE_INPUT_REQUIRED"


def rpc(url: str, method: str, params: dict) -> dict:
    reply = httpx.post(url, headers={"A2A-Version": "1.0"},
                       json={"jsonrpc": "2.0", "id": 1,
                             "method": method, "params": params},
                       timeout=30).json()
    if "error" in reply:           # errors come with HTTP 200
        raise RuntimeError(reply["error"]["message"])
    return reply["result"]

def send(url: str, text: str, job: dict | None = None) -> dict:
    message = {"role": "ROLE_USER", "parts": [{"text": text}],
               "messageId": str(uuid.uuid4())}
    if job:                        # an answer within that task
        message |= {"taskId": job["id"],
                    "contextId": job["contextId"]}
    return rpc(url, "SendMessage", {"message": message})["task"]

def words(job: dict) -> str:       # the answer, or a question
    part = job["artifacts"][0]["parts"][0]
    return part.get("text") or part["data"]["value"]


@task
def send_once(url: str, text: str, job: dict | None = None):
    return send(url, text, job)    # its result is checkpointed

def carrier_tool(url: str, post):
    @tool
    def ask_carrier(question: str) -> str:
        """Ask Pinecrest Parcel's trace desk about a parcel."""
        job = post(url, question)
        while job["status"]["state"] == WAITING:
            job = post(url, interrupt(words(job)), job)
        return words(job)
    return ask_carrier


def tasks(url: str) -> dict:       # task id -> its state
    found = rpc(url, "ListTasks", {})["tasks"]
    return {t["id"]: t["status"]["state"][11:] for t in found}


def main() -> None:
    ask = {"messages": [("user", "Where is my order LL-12006? "
                         "sofia.brandt@mailhaven.example")]}
    trace = call("ask_carrier",
                 question="Please trace PP5895484918.")
    ways = {"plain": send,
            "@task": lambda *a: send_once(*a).result()}
    with local_server({"carrier": "ch48/carrier.py:trace_desk"},
                      port=21481) as url:
        client = get_sync_client(url=url, api_key=None)
        agent_id = client.assistants.search()[0]["assistant_id"]
        carrier = f"{url}/a2a/{agent_id}"
        for way, post in ways.items():
            before = tasks(carrier)
            model = scripted(trace,
                             lambda t: t.tool_results[-1].text)
            tools = [carrier_tool(carrier, post)]
            agent = build_agent(model, tools=tools,
                                checkpointer=InMemorySaver())
            config = {"configurable": {"thread_id": way}}
            out = agent.invoke(ask, config, version="v2")
            print(f"{way}\n  asks: {out.interrupts[0].value}")
            out = agent.invoke(Command(resume="yes"), config)
            print("  answer:", out["messages"][-1].text)
            new = [s for i, s in tasks(carrier).items()
                   if i not in before]
            print("  new tasks at the carrier:", sorted(new))


if __name__ == "__main__":
    main()
