"""An approval trail on top of the audit log of 22.7.2 (27.6)."""
import larch
from langgraph.types import Command
from larch import clock

from ch22.middleware import AuditLog
from review import ASK, TENT, Ctx, build


class Trail(AuditLog):              # 22.7.2, plus the decisions
    def decide(self, agent, thread, reviewer, decision, note=""):
        config = {"configurable": {"thread_id": thread}}
        waiting = agent.get_state(config).interrupts
        if not waiting:                       # decided already
            raise LookupError(f"nothing waits on {thread}")
        asked = waiting[0].value["action_requests"]
        self.sink({"kind": "decision", "thread": thread,
                   "at": f"{clock.now():%Y-%m-%d %H:%M}",
                   "reviewer": reviewer, "decision": decision,
                   "note": note, "asked": asked})   # first, then:
        answer = {"type": decision, "message": note}
        return agent.invoke(Command(resume={"decisions": [answer]
                            * len(asked)}), config,
                            context=Ctx(reviewer))


larch.reset()
trail = Trail()                    # last: it sees the signed call
agent = build(TENT, "Refunded.", extra=[trail])
agent.invoke(ASK, {"configurable": {"thread_id": "jonah-6"}},
             context=Ctx())
clock.advance(3 * 3600)
trail.decide(agent, "jonah-6", "ST-03", "approve", "photo seen")
try:
    trail.decide(agent, "jonah-6", "ST-01", "approve")
except LookupError as e:
    print("again:", e)
d, t = trail.events[1:3]
print(d["kind"], d["at"], d["reviewer"], d["decision"], d["note"])
print(t["kind"], t["tool"], t["args"]["amount"],
      t["args"]["approved_by"], t["status"])
