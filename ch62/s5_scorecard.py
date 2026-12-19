"""The chain of 18.1 against the checked graph, paired."""
import larch
from larch.models import get_model
from larch.shop import gold

from ch18.rag import two_step
from ch51.harness import run_experiment
from ch51.policy import dataset
from ch62.docqa.evaluate import ORDER, grade
from ch62.docqa.graph import build

ASKED = {q.question: q for q in gold.questions}


def chain(inputs: dict, seed: int) -> dict:
    return two_step(get_model(seed=seed)).invoke(
        inputs["question"])


def graph(inputs: dict, seed: int) -> dict:
    return build(get_model(seed=seed)).invoke(
        {"question": inputs["question"]})


def grades(inputs: dict, outputs: dict) -> list[dict]:
    found = grade(ASKED[inputs["question"]], outputs)
    return [{"key": key, "score": key == found} for key in ORDER]


if __name__ == "__main__":
    runs = {target.__name__: run_experiment(
                target, dataset(), [grades], name=target.__name__)
            for target in (chain, graph)}
    print(f"{'of 80':18}{'chain':>7}{'graph':>7}")
    for key in ORDER:
        n = [round(runs[t].estimate(key).mean * 80) for t in runs]
        print(f"{key:18}{n[0]:7}{n[1]:7}")
    for key in ("right", "abstained (lost)"):
        c = runs["graph"].compare(runs["chain"], key)
        print(f"graph - chain, {key}: {c.diff}")
        print(f"  up {c.better}, down {c.worse}, p = {c.p:.3f}")
