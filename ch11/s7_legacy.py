"""Old way, new way: LLMChain and the pipe give the same text."""
import textwrap
import warnings

import larch
from langchain_classic.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from larch.models import scripted

larch.reset()
prompt = ChatPromptTemplate.from_template("Summarize: {ticket}")
model = scripted("Parcel stuck 8 days.", loop=True)
ticket = {"ticket": "Where is LL-12006?"}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    old = LLMChain(llm=model, prompt=prompt).invoke(ticket)
print(textwrap.fill(str(caught[0].message), 66))
print(old)
new = (prompt | model | StrOutputParser()).invoke(ticket)
print(repr(new), new == old["text"])
