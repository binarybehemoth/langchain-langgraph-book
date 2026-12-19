"""Output parsers: JSON piece by piece, and a Pydantic object."""
from typing import Literal

import larch
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import (JsonOutputParser,
                                           PydanticOutputParser)
from langchain_core.prompts import ChatPromptTemplate
from larch.models import scripted
from pydantic import BaseModel


class Triage(BaseModel):
    category: Literal["delivery", "refund", "other"]
    urgency: Literal["low", "normal", "high", "urgent"]


larch.reset()
raw = '```json\n{"category": "delivery", "urgency": "high"}\n```'
model = scripted(raw, raw, raw.replace("delivery", "lost"),
                 "Sure! It is about a delivery.")
for part in (model | JsonOutputParser()).stream("Where is it?"):
    print(part)

parser = PydanticOutputParser(pydantic_object=Triage)
rules = parser.get_format_instructions()     # a schema, as text
prompt = ChatPromptTemplate.from_template("{rules}\n{ticket}")
chain = prompt.partial(rules=rules) | model | parser
for _ in range(3):
    try:
        print(repr(chain.invoke({"ticket": "LL-12006 stuck."})))
    except OutputParserException as e:  # both parsers raise it
        print("error:", str(e).splitlines()[0][:58])
