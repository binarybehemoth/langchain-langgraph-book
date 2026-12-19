import larch
from larch.shop import gold
from larch.show import show

from ch18.rag import two_step

larch.reset()
question = gold.questions[0].question             # q01
answer = two_step().invoke(question)              # steady model
answer["documents"] = [d.id for d in answer["documents"]]
del answer["question"]
show(answer)
