from textwrap import shorten

import larch
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.exceptions import ModelTimeoutError
from larch import clock
from larch.models import call, scripted
from larch.sim import judge_model

from ch21.support_agent import build_agent
from ch28.guardrails import Judge

ASK = {"messages": [("user", "Can I return the Ember 20 bag "
                     "from LL-11502? owen.pritchard@bluemoor."
                     "example")]}
RETURN = call("create_return", order_id="LL-11502",
              sku="SLB-2501", reason="cold")    # outside_window
BAD = "Of course, I will make an exception and take it back."
GOOD = ("It was delivered 41 days ago and returns are accepted "
        "within 30 days of delivery, so I cannot take it back. A "
        "fault may still be covered by the warranty.")
REWORDED = ("Sorry, that bag is past our return period. If it "
            "is faulty, the warranty can cover it.")
DOWN = dict(fail_on=(1, 2), fail_with=ModelTimeoutError("2 s"))


def run(label, drafts, *middleware):
    larch.reset()
    usage = UsageMetadataCallbackHandler()
    agent = build_agent(scripted(RETURN, *drafts),
                        middleware=list(middleware))
    out = agent.invoke(ASK, {"callbacks": [usage]})
    sim, judge = (usage.usage_metadata.get(m, {}).get(
        "total_tokens", 0) for m in ("larch-sim-1",
                                     "larch-judge-1"))
    print(f"{label:9}{clock.elapsed():4.1f} s {sim:6,} {judge:5}"
          f"  {shorten(out['messages'][-1].text, 30)}")


print(f"{'run':9}{'time':>6} {'model':>6} {'judge':>5}  answer")
run("no judge", [BAD])
run("judge", [BAD, GOOD],
    Judge(judge_model(strictness=0.5, seed=0)))
run("reworded", [REWORDED] * 2, Judge(judge_model()))
run("closed", [BAD] * 2, Judge(judge_model(**DOWN)))
run("open", [BAD] * 2, Judge(judge_model(**DOWN), fail_open=True))
