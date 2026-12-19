"""Counting before a call: a tokenizer download or an API call."""
from langchain.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

ask = [HumanMessage("Where is my order LL-12006?")]
gpt = ChatOpenAI(model="gpt-6-luna")          # tiktoken, local
opus = ChatAnthropic(model="claude-opus-5-5")  # count_tokens API
print(gpt.get_num_tokens_from_messages(ask),
      opus.get_num_tokens_from_messages(ask))
