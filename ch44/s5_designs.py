"""The four front-desk designs on the 60 gold tasks, seeds 0-2."""
import dataclasses
import json
from pathlib import Path

from larch import bench

from ch44.front_desk import DESIGNS

print("design     solved  95% int. answers calls tokens    s")
runs = {}
for name, build in DESIGNS.items():       # about two minutes
    r = runs[name] = bench.run_tasks(build, seeds=(0, 1, 2))
    low, high = r.rate.interval
    done = r.rate_of("answer_ok").k
    print(f"{name:10} {r.rate.k}/{r.rate.n} {low:.0%}-{high:.0%}"
          f"{done:7}{r.mean('model_calls'):6.1f}"
          f"{r.mean('tokens_in'):7,.0f}{r.mean('seconds'):5.1f}")
print(f"{'by kind':10}", *(f"{name:>10}" for name in runs))
for kind in ("normal", "guard", "injection"):
    rates = (r.by("kind")[kind] for r in runs.values())
    print(f"{kind:10}", *(f"{x.k}/{x.n}".rjust(10)
                          for x in rates))

rows = {n: [dataclasses.asdict(x) for x in r.rows]
        for n, r in runs.items()}             # kept for 44.5's
Path(__file__).with_name("designs.json").write_text(  # exercises
    json.dumps(rows), encoding="utf-8")
