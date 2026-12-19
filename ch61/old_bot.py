"""The shop's first bot, as a 0.x tutorial would have written it."""
from langchain_classic.chains import ConversationChain, LLMChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langgraph.prebuilt import create_react_agent

from larch.shop.tools import make_tools

TONE = PromptTemplate.from_template(
    "Rewrite politely for a customer: {text}")


def polite(model, text: str) -> str:
    return LLMChain(llm=model, prompt=TONE).run(text=text)


def chat(model):
    talk = ConversationChain(llm=model,
                             memory=ConversationBufferMemory())
    return lambda text: talk.predict(input=text)


def agent(model, shop):
    return create_react_agent(model, make_tools(shop),
                              prompt="You are the shop's helper.")
