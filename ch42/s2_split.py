"""One agent with twelve tools against two desks."""
from langchain.tools import tool
from larch import bench, sim
from larch.models import call, get_model, scripted
from larch.shop.tools import SUPPORT_NAMES, make_tools

from ch21.support_agent import build_agent

SHELF = ("search_products", "get_product", "check_stock",
         "search_handbook")
DESKS = {"orders": [n for n in SUPPORT_NAMES if n not in SHELF],
         "catalog": SHELF}                  # 8 tools and 4 tools
CATALOG = {"product_search", "stock", "policy_question"}


def one_agent(shop, seed):
    return build_agent(get_model(seed=seed), shop=shop)


def two_desks(shop, seed):
    model = get_model(seed=seed)            # shared by both desks

    def desk(name):
        tools = make_tools(shop, names=DESKS[name])
        agent = build_agent(model, tools=tools, name=name)

        @tool(f"ask_{name}", description=f"Ask the {name} desk.")
        def ask(request: str) -> str:
            out = agent.invoke({"messages": [("user", request)]})
            return out["messages"][-1].text
        return ask

    def coordinate(turn):                   # a rule, in the open
        if turn.tool_results:               # second call: relay
            return turn.tool_results[-1].text
        said = "\n".join(m.text for m in turn.messages
                         if m.type == "human")
        intent, _ = sim.classify(said)      # as the desks read it
        name = "catalog" if intent in CATALOG else "orders"
        return call(f"ask_{name}", request=said)

    return build_agent(scripted(coordinate, loop=True),
                       tools=[desk(name) for name in DESKS],
                       system_prompt="Pass requests on.",
                       name="coordinator")


if __name__ == "__main__":
    one, two = (bench.run_tasks(build, seeds=(0, 1, 2))
                for build in (one_agent, two_desks))  # 180 runs
    for name, r in (("one agent", one), ("two desks", two)):
        print(f"{name}: solved {r.rate}")
        print(f"  complete answers {r.rate_of('answer_ok')}")
        print(f"  per task {r.mean('model_calls'):.1f} calls, "
              f"{r.mean('tokens_in'):,.0f} in, "
              f"{r.mean('tokens_out'):.0f} out, "
              f"{r.mean('seconds'):.1f} s")
    pairs = list(zip(one.rows, two.rows))
    print("solved by one agent only:",
          sum(a.passed and not b.passed for a, b in pairs))
    print("solved by two desks only:",
          sum(b.passed and not a.passed for a, b in pairs))
