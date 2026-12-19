"""Triples from a paragraph by structured output (9.3)."""
import larch
from larch.models import scripted
from larch.shop import handbook
from pydantic import BaseModel


class Triple(BaseModel):
    subject: str
    relation: str
    object: str


class Triples(BaseModel):
    triples: list[Triple]


larch.reset()
para = handbook.get("hb-004").text.split("## ")[1]  # a paragraph
FACTS = [("Boots", "exchange_window", "45 days of delivery"),
         ("boot exchange", "allowed", "once"),
         ("clearance boots", "exchange", "cannot be exchanged"),
         ("boot exchange", "return_window", "30 days")]
KEYS = ("subject", "relation", "object")
model = scripted({"triples": [      # stands for the model's reply
    dict(zip(KEYS, f)) for f in FACTS]})
reply = model.with_structured_output(Triples).invoke(
    [("system", "List the facts as triples."), ("human", para)])
for t in reply.triples:             # a cheap check: word for word
    print("ok " if t.object in para else "NOT", t.subject, "|",
          t.relation, "|", t.object)
