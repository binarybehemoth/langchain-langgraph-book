"""A chat prompt template: a history, partials, three failures."""
import larch
from langchain_core.prompts import (ChatPromptTemplate,
                                    MessagesPlaceholder)
from larch import clock
from larch.models import scripted
from larch.show import show

larch.reset()
SYSTEM = "You are the shop assistant of {shop}. Today is {today}."
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history", optional=True),  # messages
    ("human", "{question}"),
]).partial(shop="Larch & Lantern",
           today=lambda: clock.today().isoformat())  # per call
model = scripted("You asked about LL-10423.")
chain = prompt | model                  # format, then call
chain.invoke({"history": [("human", "Did LL-10423 arrive?"),
                          ("ai", "Yes, on November 22.")],
              "question": "Which order did I ask about?"})
show(model.last_turn.messages)          # what the model got


def render(human: str, **values: str) -> str:
    try:                     # SYSTEM, then one human template
        t = ChatPromptTemplate.from_messages(
            [("system", SYSTEM), ("human", human)])
        out = t.invoke({"shop": "Larch & Lantern",
                        "today": "2026-12-01", **values})
        return out.to_messages()[1].content
    except (KeyError, ValueError) as e:
        text = str(e.args[0]).split(" is ", 1)[-1]
        return f"{type(e).__name__}: {text.split('.')[0]}"


asked = "Is {today} a holiday?"          # a customer's own words
typo = "I typed {x} by mistake."
print(render('Reply as JSON: {"answer": "..."}'))
print(render("Customer: " + asked))      # text pasted into ...
print(render("Customer: " + typo))       # ... the template
print(render("Customer: {note}", note=f"{asked} {typo}"))
