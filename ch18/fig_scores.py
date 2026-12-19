"""Figure 18.1: the best cosine score of answerable and
unanswerable gold questions (dense search, current documents)."""
from statistics import median

from larch import plots
from larch.shop import gold

from ch16.retrievers import dense, hybrid, keyword


def tops(search):
    """Score of the best chunk: (answerable, unanswerable)."""
    out = ([], [])
    for q in gold.questions:
        hit = search.invoke(q.question)[0]
        out[not q.doc_ids].append(hit.metadata["score"])
    return out


for name, make in (("dense", dense), ("keyword", keyword),
                   ("hybrid", hybrid)):
    ans, un = tops(make(1, current_only=True))
    lose = sum(x <= max(un) for x in ans)
    print(f"{name}: answerable min {min(ans):.3f} median "
          f"{median(ans):.3f}; unanswerable {min(un):.3f} to "
          f"{max(un):.3f}; refusing all 8 refuses {lose} of 72")

ans, un = tops(dense(1, current_only=True))
fig, ax = plots.fig(height=1.3)
for row, (values, marker) in enumerate(((un, "s"), (ans, "o"))):
    ys = [row + 0.12 * ((i * 3) % 5 - 2)
          for i in range(len(values))]          # jitter
    ax.plot(values, ys, marker, ms=4.5, mec="#000",
            mfc="#000" if marker == "s" else "none", ls="none")
ax.set_yticks([0, 1], ["unanswerable (8)", "answerable (72)"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("cosine similarity of the best chunk")
ax.grid(axis="y", visible=False)
print(plots.save(fig, "ch18-scores").name)
