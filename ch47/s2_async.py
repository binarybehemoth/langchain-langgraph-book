"""A deep agent that starts a report in the background."""
import time
from textwrap import fill

from deepagents import AsyncSubAgent, create_deep_agent
from langchain.tools import tool

from larch import shop
from larch.models import call, scripted


@tool
def count_open_tickets() -> dict:
    """Count the open tickets per category."""
    time.sleep(2)                           # a slow report
    rows = shop.default().query(
        "SELECT category, count(*) AS n FROM tickets"
        " WHERE status != 'solved' GROUP BY category")
    return {r["category"]: r["n"] for r in rows[:3]}


def write(turn):                            # the reporter's model
    if not turn.tool_results:
        return call("count_open_tickets")
    return "Open: " + turn.tool_results[-1].content


reporter = create_deep_agent(
    scripted(write, loop=True), [count_open_tickets],
    name="reporter")


def answer(turn):                           # the lead's script
    if "async subagent task" in turn.last_human:
        return "The report is in."          # woken by the child
    if not turn.since_human():
        return call("start_async_task", subagent_type="reporter",
                    description="Count the open tickets.")
    return "Started; you will hear when it is done."


lead = create_deep_agent(
    scripted(answer, loop=True), name="lead", subagents=[
        AsyncSubAgent(name="reporter", graph_id="reporter",
                      description="Reports on tickets.")])

if __name__ == "__main__":
    from langgraph_sdk import get_sync_client
    from ch47.local_server import local_server
    graphs = {"lead": "ch47/s2_async.py:lead",
              "reporter": "ch47/s2_async.py:reporter"}
    with local_server(graphs, port=21471) as url:
        client = get_sync_client(url=url)
        thread = client.threads.create()["thread_id"]
        ask = {"role": "user", "content": "The weekly report."}
        out = client.runs.wait(thread, "lead",
                               input={"messages": [ask]})
        print("at once:", out["messages"][-1]["content"])
        for _ in range(150):                # at most 30 s
            if len(runs := client.runs.list(thread)) == 2:
                break                       # a second run came
            time.sleep(0.2)
        client.runs.join(thread, runs[0]["run_id"])
        state = client.threads.get_state(thread)["values"]
        msgs = state["messages"]
        print("runs:", len(runs), "| messages:",
              *(m["type"] for m in msgs))
        note = msgs[4]["content"]           # text blocks
        print(fill(note[0]["text"], 66))
        print("result:", note[3]["text"])
        print("lead, woken up:", msgs[-1]["content"])
