import larch
from langchain.agents.middleware import after_model
from langchain.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from larch.models import call, scripted

from ch21.support_agent import build_agent

NO = "Refunds go to our staff; I have passed yours on."


def no_refunds(answer_first: bool):
    @after_model(can_jump_to=["end"])
    def guard(state, runtime) -> dict | None:
        ai = state["messages"][-1]
        calls = ai.tool_calls
        if all(c["name"] != "refund_order" for c in calls):
            return None
        answers = [ToolMessage("refused: refunds go to staff",
                               tool_call_id=c["id"],
                               name=c["name"], status="error")
                   for c in calls]
        return {"jump_to": "end", "messages": [
            *(answers if answer_first else []), AIMessage(NO)]}
    return guard


for answer_first in (False, True):
    larch.reset()
    model = scripted(call("refund_order", order_id="LL-10423",
                          amount=54.0, reason="broken"),
                     "Glad to.")
    agent = build_agent(model, checkpointer=InMemorySaver(),
                        middleware=[no_refunds(answer_first)])
    cfg = {"configurable": {"thread_id": str(answer_first)}}
    for turn in ("Refund LL-10423, please.", "Thanks!"):
        agent.invoke({"messages": [("user", turn)]}, cfg)
    sent = model.last_turn.messages         # turn 2, as sent
    asked = {c["id"] for m in sent if m.type == "ai"
             for c in m.tool_calls}
    answered = {m.tool_call_id for m in sent if m.type == "tool"}
    print(f"answer_first={answer_first!s:5}",
          " ".join(m.type for m in sent),
          "| unanswered:", len(asked - answered))
