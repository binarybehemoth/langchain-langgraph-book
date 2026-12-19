"""The chart of 41.7: bytes of each checkpoint row."""
from larch import plots

from s7_delta import STEPS, Delta, Whole, run

whole, delta = run(Whole), run(Delta)
steps = list(range(-1, STEPS + 1))        # one row per checkpoint
fig, ax = plots.fig(height=2.4)
drawn = plots.lines(ax, steps, {
    "saved whole (operator.add)":
        [b / 1000 for b in whole["rows"]],
    "DeltaChannel, a copy every 50":
        [b / 1000 for b in delta["rows"]]}, labels="legend")
for line in drawn:
    line.set_markevery(10)
ax.set_xlabel("step of the thread (one checkpoint row per step)")
ax.set_ylabel("bytes in the row (KB)")
ax.set_xlim(0, STEPS)
print(plots.save(fig, "ch41-delta"))
