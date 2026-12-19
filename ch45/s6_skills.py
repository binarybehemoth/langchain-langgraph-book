"""Three handbook procedures as skills, against one big prompt."""
from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data

import larch
from larch.cost import Budget
from larch.models import call, scripted
from larch.shop import handbook
from larch.shop.tools import make_tools

SKILLS = {"stuck-parcels": ("hb-048", "No carrier scan for days;"
                            " trace, reship or refund."),
          "refund-authority": ("hb-042", "Who may approve"
                               " a refund."),
          "escalation": ("hb-044", "When to hand a case on.")}
files = {"/memory/AGENTS.md": create_file_data(
    "<!-- staff only -->\nSign replies as the shop assistant.\n")}
for name, (doc_id, about) in SKILLS.items():
    head = f"---\nname: {name}\ndescription: {about}\n---\n"
    files[f"/skills/{name}/SKILL.md"] = create_file_data(
        head + handbook.get(doc_id).text)
everything = "\n\n".join(handbook.get(d).text
                         for d, _ in SKILLS.values())

READ = call("read_file",
            file_path="/skills/stuck-parcels/SKILL.md")
WORK = [call("track_shipment", order_id="LL-12006"),
        call("create_ticket",
             email="sofia.brandt@mailhaven.example",
             subject="Trace LL-12006", body="No scan 8 days.",
             priority="high"), "A trace is open."]
ASK = {"parcel": "Where is LL-12006? "
                  "sofia.brandt@mailhaven.example",
       "thanks": "Thanks, that is all."}

def run(steps, ask, **how):
    larch.reset()
    model, bill = scripted(*steps), Budget()
    agent = create_deep_agent(
        model,
        make_tools(names=("track_shipment", "create_ticket")),
        memory=["/memory/AGENTS.md"], **how)
    agent.invoke({"messages": [("user", ASK[ask])],
                  "files": files}, {"callbacks": [bill]})
    line = f"{ask}: calls {bill.calls}, {bill.input_tokens:,} in"
    return line, model.last_turn.system

for name, how, steps in [
        ("skills", {"skills": ["/skills/"]}, [READ, *WORK]),
        ("one prompt", {"system_prompt": everything}, WORK)]:
    parcel, system = run(steps, "parcel", **how)
    thanks, _ = run(["Glad to help."], "thanks", **how)
    print(f"{name:10} {parcel} | {thanks}")
    print("           steps:", "open a carrier trace" in system,
          "| memory:", "Sign replies" in system,
          "| comment:", "staff only" in system)
