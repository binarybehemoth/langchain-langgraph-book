"""A pause saved by one process, decided by another (27.5)."""
import subprocess
import sys

import larch
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from larch import clock, shop

from review import ASK, SCRATCH, TENT, Ctx, build

APPROVE = Command(resume={"decisions": [{"type": "approve"}]})
REVIEWER = Ctx("ST-03")            # the reviewer's login
DB = SCRATCH / "ch27" / "approvals.sqlite"
first = len(sys.argv) == 1           # else: the second process
if first:
    DB.unlink(missing_ok=True)       # a clean start

larch.reset()
with SqliteSaver.from_conn_string(str(DB)) as saver:
    if first:                        # process 1: ask, then exit
        build(TENT, saver=saver).invoke(ASK, {"configurable": {
            "thread_id": "jonah-5"}}, context=Ctx())
    else:                            # process 2: two days later
        clock.advance(2 * 86_400)
        shop.refund_order("LL-10877", 349.0, "replaced by phone",
                          approved_by="ST-04")       # meanwhile
        agent = build("It was refunded already.", saver=saver)
        for thread in {c.config["configurable"]["thread_id"]
                       for c in saver.list(None)}:   # what waits?
            config = {"configurable": {"thread_id": thread}}
            snap = agent.get_state(config)
            req = snap.interrupts[0].value["action_requests"][0]
            print("process 2:", thread, "waits for", req["name"],
                  req["args"]["amount"])
            out = agent.invoke(APPROVE, config, context=REVIEWER)
            print("  approved:", out["messages"][-2].text[:49])
if first:                            # a new Python, started later
    later = subprocess.run([sys.executable, __file__, "later"],
                           capture_output=True, text=True)
    print(later.stdout, end="")
