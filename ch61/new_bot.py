"""The same bot on LangChain 1.7 and LangGraph 1.3."""
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import InMemorySaver

from larch.shop.tools import make_tools

TONE = PromptTemplate.from_template(
    "Rewrite politely for a customer: {text}")


def polite(model, text: str) -> str:
    chain = TONE | model | StrOutputParser()
    return chain.invoke({"text": text})


def chat(model, thread: str = "maya"):
    talk = create_agent(model, checkpointer=InMemorySaver())
    me = {"configurable": {"thread_id": thread}}

    def say(text: str) -> str:
        out = talk.invoke({"messages": [("user", text)]}, me)
        return out["messages"][-1].content
    return say


def agent(model, shop):
    return create_agent(model, make_tools(shop),
                        system_prompt="You are the shop's helper.")
