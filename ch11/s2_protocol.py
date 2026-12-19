"""One protocol: a prompt, a model and a parser, called alike."""
import larch
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from larch.models import scripted

larch.reset()
prompt = ChatPromptTemplate.from_template("Summarize: {ticket}")
model = scripted("Parcel stuck 8 days.", loop=True)
parser = StrOutputParser()
ticket = {"ticket": "Order LL-12006 has not moved since Nov 23."}

value = prompt.invoke(ticket)                 # one step at a time
reply = model.invoke(value)
print(type(value).__name__, type(reply).__name__,
      repr(parser.invoke(reply)))
print(len(prompt.batch([ticket, ticket])), "prompt values,",
      [piece.text for piece in model.stream(value)])
chain = prompt | model | parser               # the same, composed
print(repr(chain.invoke(ticket)), chain.input_schema.__name__)
