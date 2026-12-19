from collections import Counter

import larch
from langchain_core.runnables import RunnableLambda
from larch.models import get_model

from ch16.measure import QUESTIONS, measure
from ch16.retrievers import dense

larch.reset()
model = get_model(seed=0)       # seeded; answers with no context
guess = RunnableLambda(lambda q: model.invoke(q).text)
plain = measure(dense())["hits"]
hyde = measure(guess | dense())["hits"]        # search the guess
print(f"plain {len(plain)}, HyDE {len(hyde)}: better "
      f"{len(hyde - plain)}, worse {len(plain - hyde)}")
guesses = guess.batch([q.question for q in QUESTIONS])
text, n = Counter(guesses).most_common(1)[0]
print(f"{n} x {text[:60]}")
