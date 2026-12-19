"""Figure of 35.6: the thread of s6_travel.py after a replay and a fork."""
import contextlib
import io

from larch import draw

with contextlib.redirect_stdout(io.StringIO()):   # run it quietly
    from ch35 import s6_travel as run

print(draw.timeline(list(run.agent.get_state_history(run.cfg))))
