"""One graph, three doors: RemoteGraph, A2A and MCP."""
import asyncio

from fastmcp import Client
from langgraph.pregel.remote import RemoteGraph
from langgraph_sdk import get_sync_client

from ch47.local_server import local_server
from ch48.s3_ask_carrier import send

TEXT = "Please trace PP5895484918."


async def through_mcp(url: str) -> str:
    async with Client(url + "/mcp") as mcp:   # graph as a tool
        tool = (await mcp.list_tools())[0]
        result = await mcp.call_tool(tool.name,
                                     {"messages": TEXT})
    return result.content[0].text


with local_server({"carrier": "ch48/carrier.py:trace_desk"},
                  port=21485) as url:
    graph = RemoteGraph("carrier", url=url, api_key=None)
    out = graph.invoke({"messages": [{"role": "user",
                                      "content": TEXT}]})
    print("RemoteGraph: keys", sorted(out))
    client = get_sync_client(url=url, api_key=None)
    agent_id = client.assistants.search()[0]["assistant_id"]
    job = send(f"{url}/a2a/{agent_id}", TEXT)
    print("A2A: task", job["status"]["state"][11:], "| artifact",
          job["artifacts"][0]["name"])
    text = asyncio.run(through_mcp(url))
    print(f"MCP: {len(text):,} characters of text, the pause "
          f"inside: {'__interrupt__' in text}")
    print("threads kept by the server:",
          len(client.threads.search()))
