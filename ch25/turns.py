"""Maya's five turns of scenario S8, and helpers that send them."""
TURNS = [
    "Hello, I am Maya Ortiz, maya.ortiz@fernmail.example. "
    "Where is my order LL-10423?",
    "How many days do I get to swap my hiking boots for the "
    "next size up?",
    "Is the Cairnway Alpine 2 Tent in stock?",
    "What would shipping cost for the Basecamp 6 family tent "
    "to Germany?",
    "Which order did I ask about?",
]
LOOKUP = ["get_order", "track_shipment", "search_handbook",
          "search_products", "check_stock"]    # read-only tools


def ask(agent, text: str, config: dict | None = None) -> dict:
    """One customer turn: send the new message, get the state."""
    return agent.invoke({"messages": [("user", text)]}, config)


def conversation(agent, thread_id: str = "maya-1") -> list[str]:
    """Send the five turns on one thread; print the input tokens
    of each turn's last model call, the messages the thread keeps
    and the fifth answer; return the five answers."""
    config = {"configurable": {"thread_id": thread_id}}
    answers, sent = [], []
    for text in TURNS:
        last = ask(agent, text, config)["messages"][-1]
        answers.append(last.text)
        sent.append(f"{last.usage_metadata['input_tokens']:,}")
    kept = len(agent.get_state(config).values["messages"])
    print("tokens:", *sent, "| kept:", kept)
    print("fifth: ", answers[-1])
    return answers
