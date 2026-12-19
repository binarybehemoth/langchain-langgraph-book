"""A tracer of our own: every run of a program, as a tree."""
from langchain_core.tracers.base import BaseTracer

from larch import clock


class Tracer(BaseTracer):
    """Collects the runs of a program; .roots holds the trees."""

    def __init__(self, now=clock.elapsed):
        super().__init__()
        self.now, self.roots, self.times = now, [], {}

    def _on_run_create(self, run):      # any run has started
        self.times[run.id] = [self.now(), self.now()]

    def _on_run_update(self, run):      # any run has ended
        self.times[run.id][1] = self.now()

    def _persist_run(self, run):        # a root run has ended
        self.roots.append(run)

    def seconds(self, run):
        begin, end = self.times[run.id]
        return end - begin

    def show(self, run=None, depth=0):  # one line per run
        for r in [run] if run else self.roots:
            name = "  " * depth + r.name
            tokens = "{:>7,} {:>5,}".format(*usage(r))
            error = (r.error or "").splitlines()[:1]
            took = self.seconds(r)
            line = f"{r.run_type:6}{name:24}{took:5.1f}s{tokens}"
            print(f"{line} {''.join(error)[:20]}".rstrip())
            for child in r.child_runs:
                self.show(child, depth + 1)


def usage(run):           # (input, output) tokens, summed
    if run.run_type == "llm" and run.outputs:
        message = run.outputs["generations"][0][0]["message"]
        u = message["kwargs"].get("usage_metadata") or {}
        return u.get("input_tokens", 0), u.get("output_tokens", 0)
    below = [usage(child) for child in run.child_runs]
    return tuple(map(sum, zip(*below))) if below else (0, 0)
