"""Figure of 51.1: how often the better version looks better
when n questions are tried. Saves images/charts/ch51-few.png;
same draws as s1_few.py (20,000 per n, seeded with n)."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"  # a real model's stay
OFF = KEYS + "^OTEL_|^LANG(SMITH|CHAIN)_(?!ENDPOINT$)"
for name in list(os.environ):  # 1. no key, no tracing setting
    if re.search(OFF, name):
        del os.environ[name]
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"
LOCAL = "http://127.0.0.1:"
for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
    if not os.environ.get(name, "").startswith(LOCAL):
        os.environ[name] = LOCAL + "9"         # 2. discard port

import numpy as np

from larch import plots

from ch51.harness import Experiment

four = Experiment.load("k4.json").per_example("correct")
two = Experiment.load("k2.json").per_example("correct")
ids = sorted(four)
a = np.array([four[i] for i in ids])
b = np.array([two[i] for i in ids])
sizes = [3, 5, 10, 20, 40, 80, 160]
ahead, tie, behind = [], [], []
for n in sizes:
    rng = np.random.default_rng(n)
    pick = rng.integers(0, len(ids), (20_000, n))
    gap = a[pick].sum(axis=1) - b[pick].sum(axis=1)
    ahead.append(np.mean(gap > 0))
    tie.append(np.mean(gap == 0))
    behind.append(np.mean(gap < 0))
    print(n, f"{ahead[-1]:.3f} {tie[-1]:.3f} {behind[-1]:.3f}")

fig, ax = plots.fig(height=1.85)
ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle=":")
plots.lines(ax, sizes, {"k = 4 ahead": ahead, "tie": tie,
                        "k = 2 ahead": behind}, labels="none")
for text, x, y, dx, dy in (
        ("k = 4 ahead", 160, ahead[-1], 6, 0),
        ("tie", 5, tie[1], 7, 5),
        ("k = 2 ahead", 3, behind[0], 2, 9),
        ("50%: a coin toss", 40, 0.5, 0, 6)):
    ax.annotate(text, (x, y), xytext=(dx, dy),
                textcoords="offset points", fontsize=plots.MIN_PT,
                va="center", annotation_clip=False)
ax.set_xscale("log", base=2)
ax.set_xticks(sizes, [str(n) for n in sizes])
ax.minorticks_off()
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0],
              ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("questions tried, drawn at random from the 80")
ax.set_ylabel("share of 20,000 draws")
print(plots.save(fig, "ch51-few"))
