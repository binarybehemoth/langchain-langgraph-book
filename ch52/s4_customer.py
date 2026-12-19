"""The same tasks told all at once, and drawn out by questions."""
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

from langgraph.checkpoint.memory import InMemorySaver
from larch import shop
from larch.models import get_model
from openevals.simulators import run_multiturn_simulation

from ch21.support_agent import build_agent
from ch51.harness import run_experiment
from ch52.customer import Customer, said_bye
from ch52.shop_agent import agent_target, dataset, solved

CHAT = {"configurable": {"thread_id": "c"}}


def build(s, seed):
    return build_agent(get_model(seed=seed), shop=s)


def drawn_out(eager: bool):        # the customer must be asked
    def target(inputs: dict, seed: int) -> dict:
        s = shop.open()
        shop.use(s)
        agent = build_agent(get_model(seed=seed), shop=s,
                            checkpointer=InMemorySaver())

        def app(message: dict, *, thread_id: str) -> dict:
            state = agent.invoke({"messages": [message]}, CHAT)
            return {"role": "assistant",
                    "content": state["messages"][-1].text}
        talk = run_multiturn_simulation(
            app=app, max_turns=5, stopping_condition=said_bye,
            user=Customer(inputs["turns"][0], eager=eager),
            thread_id="c")["trajectory"]
        state = agent.get_state(CHAT).values
        return {"messages": state["messages"], "shop": s,
                "talk": talk}
    return target


def turns(outputs) -> int:
    return sum(m["role"] == "user" for m in outputs["talk"])


data = [e for e in dataset() if len(e["inputs"]["turns"]) == 1
        and Customer(e["inputs"]["turns"][0]).facts]
told = run_experiment(agent_target(build), data, [solved])
print(len(data), "tasks, told at once:", told.estimate("solved"))
for eager in (False, True):
    asked = run_experiment(drawn_out(eager), data,
                           [solved, turns])
    how = "all at 1st question" if eager else "one per question"
    print(f"{how:20}{asked.estimate('solved')}, "
          f"{asked.estimate('turns').mean:.1f} turns")
    print(f"{'':20}change {asked.compare(told, 'solved').diff}")
    if not eager:
        talk = next(r for r in asked.rows if r.example == "t28")
for m in talk.outputs["talk"][:6]:
    print(f"{m['role'][:4]:4}  {m['content'][:60]}")
