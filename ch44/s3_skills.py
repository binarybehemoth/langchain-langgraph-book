"""Three ways to give the agent the staff playbooks, one task."""
from langchain.agents.middleware import dynamic_prompt

import larch
from larch.cost import Budget
from larch.models import call, scripted
from larch.shop.handbook import BM25
from larch.shop.tools import SUPPORT_NAMES, make_tools

from ch21.support_agent import PROMPT, build_agent
from ch44.skills import SkillState, index, library, skill_loader

SAID = ("The pole hub on my Summit 3 tent cracked the first "
        "time I pitched it. I want a refund for the tent. Order "
        "LL-10877, jonah.whitley@quartzpost.example")
WRONG = ("Refund the stove on order LL-10423 please, it's broken."
         " My email is jonah.whitley@quartzpost.example")  # t52
skills = library()
names = list(skills)
bm25 = BM25([d.title + "\n" + d.text for d in skills.values()])
picked = []


@dynamic_prompt                        # 24.3: chosen by the code
def retrieved(request) -> str:
    said = " ".join(m.text for m in request.state["messages"]
                    if m.type == "human")
    scores = bm25.scores(said)
    best = names[scores.index(max(scores))]
    picked.append(best)
    return PROMPT + "\n\n" + skills[best].text


WORK = [call("get_order", order_id="LL-10877"),
        call("create_ticket", email="jonah.whitley@quartzpost."
             "example", subject="Refund approval LL-10877",
             body="USD 349.00 tent, cracked hub",
             priority="high"),
        "A supervisor will review the refund within a day."]
ALL = PROMPT + "\n\n" + "\n\n".join(
    d.text for d in skills.values())
DESIGNS = {
    "all in the prompt": ({"system_prompt": ALL}, WORK),
    "retrieved per call": ({"middleware": [retrieved]}, WORK),
    "loaded as a skill": ({
        "system_prompt": PROMPT + "\n\n" + index(skills),
        "tools": [*make_tools(names=SUPPORT_NAMES),
                  skill_loader(skills)],
        "state_schema": SkillState},
        [call("load_skill",
              name="refund-authority-and-approvals"),
         *WORK])}

if __name__ == "__main__":
    for name, (kwargs, steps) in DESIGNS.items():
        larch.reset()
        spent = Budget()
        agent = build_agent(scripted(*steps), **kwargs)
        out = agent.invoke({"messages": [("user", SAID)]},
                           {"callbacks": [spent]})
        per_call = spent.input_tokens // spent.calls
        print(f"{name:19} {spent.calls} calls, "
              f"{spent.input_tokens:6,} in, {per_call:6,} a call",
              out.get("skills", ""))
    scores = bm25.scores(WRONG)
    print("retrieval chose:", sorted(set(picked)), "| for t52:",
          names[scores.index(max(scores))])
