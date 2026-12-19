import larch
from larch.models import get_model
from larch.shop import gold

from ch16.retrievers import best
from ch18.rag import SYSTEM, format_context

LOOSE = ("You are the shop assistant of Larch & Lantern. "
         "Answer in at most 3 sentences.")      # no grounding

larch.reset()
q08 = gold.questions[7].question                # unanswerable
context = "\nContext:\n" + format_context(best(4).invoke(q08))
for rules in (SYSTEM, LOOSE):
    reply = get_model().invoke([("system", rules + context),
                                ("human", q08)])
    print(reply.text)
