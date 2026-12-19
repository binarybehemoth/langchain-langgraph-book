"""Structured output on the wire: a JSON Schema in the request."""
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

import larch
from larch import wire
from larch.models import scripted

larch.reset()
KEY = {"Authorization": "Bearer larch"}


class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no other keys
    category: Literal["delivery", "refund", "other"]
    urgency: Literal["low", "high"]
    order_id: str | None


FORMAT = {"type": "json_schema", "json_schema": {
    "name": "Triage", "strict": True,
    "schema": Triage.model_json_schema()}}
TICKET = "My parcel LL-12006 has not moved for 8 days!"
replies = scripted({"category": "delivery", "urgency": "high",
                    "order_id": "LL-12006"},
                   {"category": "parcel", "urgency": 3})
with wire.serve(replies, port=21045) as srv:
    url = srv.base_url + "/chat/completions"
    for attempt in (1, 2):
        r = httpx.post(url, headers=KEY, json={
            "model": "larch-sim-1", "response_format": FORMAT,
            "messages": [{"role": "user", "content": TICKET}]})
        text = r.json()["choices"][0]["message"]["content"]  # str
        try:
            print(attempt, repr(Triage.model_validate_json(text)))
        except ValidationError as e:
            for err in e.errors():
                print(attempt, err["loc"][0], "-", err["msg"])
