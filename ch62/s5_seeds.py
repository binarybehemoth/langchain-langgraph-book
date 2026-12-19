"""Seeds 0, 1 and 2: counts per seed, moves, paired differences."""
from collections import Counter

from ch51.harness import run_experiment
from ch51.policy import dataset

from s5_scorecard import chain, graph, grades

runs = {target.__name__: run_experiment(
            target, dataset(), [grades], repetitions=3,
            name=target.__name__)
        for target in (chain, graph)}
for key in ("right", "wrong", "invented", "abstained (lost)"):
    per_seed = {t: [int(sum(r.scores[key] for r in e.rows
                            if r.repetition == s))
                    for s in range(3)] for t, e in runs.items()}
    print(f"{key:17} chain", *per_seed["chain"],
          "  graph", *per_seed["graph"])


def kind(row) -> str:
    return next(k for k, v in row.scores.items() if v)


moves = Counter((kind(c), kind(g)) for c, g in zip(
    runs["chain"].rows, runs["graph"].rows)
    if c.repetition == 0 and kind(c) != kind(g))
print("seed 0, chain -> graph:", sorted(moves.items()))
for key in ("right", "abstained (lost)"):
    c = runs["graph"].compare(runs["chain"], key)
    print(f"graph - chain, {key}: {c.diff}")
