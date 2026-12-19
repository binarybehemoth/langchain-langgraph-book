"""One door between the company's agents and the models."""
import os
import re

# First lines of every file of this chapter: no trace and no key
# can leave this machine, whatever the shell holds (50.3.1).
for name in list(os.environ):
    if re.search(r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|^OTEL_"
                 r"|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from collections import Counter

import httpx
import openai
from fastapi import FastAPI, Header, HTTPException, Request
from langchain_openai import ChatOpenAI

import larch
from ch55.serve import running
from larch import wire

TEAMS = {"tk-support-1f9c": "support",       # made-up team keys
         "tk-marketing-7d20": "marketing"}
MODELS = {"support": {"larch-sim-1"}, "marketing": set()}
REAL_KEY = "made-up-provider-key"            # only the gateway
calls, tokens = Counter(), Counter()
gateway = FastAPI()


@gateway.post("/v1/chat/completions")
async def chat(request: Request, authorization: str = Header()):
    team = TEAMS.get(authorization.removeprefix("Bearer "))
    if team is None:
        raise HTTPException(401, "unknown team key")
    body = await request.json()
    if body["model"] not in MODELS[team]:
        raise HTTPException(403, f"{team}: model not allowed")
    async with httpx.AsyncClient(timeout=30) as client:
        answer = await client.post(
            UPSTREAM + "/chat/completions", json=body,
            headers={"authorization": f"Bearer {REAL_KEY}"})
    calls[team] += 1
    tokens[team] += answer.json()["usage"]["total_tokens"]
    return answer.json()


def model_for(key: str) -> ChatOpenAI:      # what an agent holds
    return ChatOpenAI(model="larch-sim-1", api_key=key,
                      base_url="http://127.0.0.1:21600/v1",
                      max_retries=0, timeout=30)


larch.reset()
with wire.serve() as upstream, running(gateway, 21600):
    UPSTREAM = upstream.base_url
    reply = model_for("tk-support-1f9c").invoke(
        "Where is my order LL-12006?")
    print("support  :", reply.text[:42], "...")
    for who, key in (("marketing", "tk-marketing-7d20"),
                     ("stranger ", "tk-guessed-0000")):
        try:
            model_for(key).invoke("Write a slogan for boots.")
        except openai.APIStatusError as error:
            print(f"{who}:", error.status_code, error.body)
    print("calls    :", dict(calls), "tokens:", dict(tokens))
    print("upstream :", upstream.calls, "request(s)")
