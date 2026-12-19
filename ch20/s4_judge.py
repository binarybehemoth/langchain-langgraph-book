import larch
from langsmith import tracing_context
from larch import bench
from larch.models import get_model
from larch.show import show
from larch.sim import judge_model
from openevals.llm import create_llm_as_judge

from ch16.measure import QUESTIONS          # the 72 answerable
from ch18.rag import two_step

SEED = 0
PROMPT = """Grade the answer against the reference.
Question: {inputs}
Answer: {outputs}
Reference: {reference_outputs}
Required facts: {facts}"""

larch.reset()
answers = two_step(get_model(seed=SEED)).batch(
    [q.question for q in QUESTIONS])
labels = [all(f.lower() in a["answer"].lower() for f in q.facts)
          for q, a in zip(QUESTIONS, answers)]   # rule of 20.3
for continuous in (False, True):            # yes/no, or 0 to 1
    judge = create_llm_as_judge(
        prompt=PROMPT, continuous=continuous,
        judge=judge_model(seed=SEED), feedback_key="correct")
    agree = wrong_passed = 0
    for q, a, right in zip(QUESTIONS, answers, labels):
        with tracing_context(enabled=False):    # nothing leaves
            r = judge(inputs=q.question, outputs=a["answer"],
                      reference_outputs=q.answer,
                      facts="; ".join(q.facts))
        agree += (r["score"] >= 0.5) == right
        wrong_passed += r["score"] >= 0.5 and not right
    low, high = bench.wilson(agree, len(labels))
    show(f"{q.id}: {r['score']} ({r['comment']})")
    print(f"agrees on {agree} of 72 ({low:.2f}-{high:.2f}), "
          f"passes {wrong_passed} of {labels.count(False)} wrong")
