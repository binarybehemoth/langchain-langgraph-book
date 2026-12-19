from textwrap import shorten

import larch
from larch.models import scripted
from larch.show import show

from ch18.rag import two_step

STANDALONE = ("Rewrite the customer's last message as a question "
              "that makes sense on its own. Reply with it only.")

larch.reset()
ask = two_step()                                  # steady model
first = "How much does the Cairnway camp chair cost?"
history = [("human", first), ("ai", ask.invoke(first)["answer"])]
follow_up = "What is its weight limit?"
rewriter = scripted("What is the weight limit of the Cairnway "
                    "camp chair?")            # stands for a model
standalone = rewriter.invoke([("system", STANDALONE), *history,
                              ("human", follow_up)]).text
for question in (follow_up, standalone):
    answer = ask.invoke(question)
    print([d.id for d in answer["documents"]])
    show(shorten(answer["answer"], 110))
