"""Our own routes, served beside the Agent Server's."""
from fastapi import FastAPI, HTTPException, Request
from langgraph_sdk import get_client

app = FastAPI()


@app.get("/shop/inbox")
async def inbox(request: Request) -> list[dict]:
    """What waits for a decision, for the people who decide."""
    if "supervisor" not in request.user.permissions:
        raise HTTPException(403, "supervisors only")
    waiting = await get_client().threads.search(   # in process,
        status="interrupted")                      # no login
    return [{"owner": t["metadata"].get("owner"),
             "asks": [r["name"] for i in found
                      for r in i["value"]["action_requests"]]}
            for t in waiting
            for found in t["interrupts"].values()]
