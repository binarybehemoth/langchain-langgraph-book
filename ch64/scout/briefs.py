"""Research briefs made of gold questions, and the scripted lead.

The stand-in models cannot plan. Brief.lead() writes the lead's
decisions down as a script: the plan, the delegation and the call
that writes the report are fixed here, not chosen by any model.
"""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from dataclasses import dataclass

from larch.models import call, scripted
from larch.shop import gold

ASKED = {q.id: q for q in gold.questions}


@dataclass
class Brief:
    title: str
    ids: tuple[str, ...]

    @property
    def plan(self) -> list[str]:
        return [ASKED[i].question for i in self.ids]

    def lead(self, *more):
        """The lead's decisions, SCRIPTED (no model chooses them):
        plan, delegate, have the report written, stop."""
        todos = [{"content": q, "status": "pending"}
                 for q in self.plan]       # scripted: the plan
        tasks = [call("task", description=q,
                      subagent_type="researcher")
                 for q in self.plan]       # scripted: one message
        write = call("write_report", title=self.title)
        return scripted(call("write_todos", todos=todos), tasks,
                        write, *more, "The report is ready.")


WEEK = Brief("This week's questions: returns and warranty",
             ("q03", "q29", "q25", "q22", "q08"))
BRIEFS = [WEEK] + [Brief(title, tuple(ids.split()))
                   for title, ids in (
    ("Shipping", "q07 q12 q14 q15 q10"),
    ("Stoves and fuel", "q38 q42 q46 q50 q13"),
    ("Warranty", "q21 q23 q24 q48 q55"),
    ("Refund rules", "q56 q57 q69 q72 q77"),
    ("Accounts", "q58 q59 q63 q71 q78"),
    ("Parcels", "q16 q17 q68 q76 q09"),
    ("Gear advice", "q31 q33 q34 q36 q54"))]
