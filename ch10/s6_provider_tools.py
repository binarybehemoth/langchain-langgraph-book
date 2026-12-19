"""Tools the provider runs: declared, inspected, not called."""
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from larch.shop.tools import make_tools

ASK = "Is there a recall on the Spark 2 stove?"
openai = ChatOpenAI(model="gpt-6-luna", api_key="placeholder")
bound = openai.bind_tools([{"type": "web_search"}])
body = openai._get_request_payload(ASK, **bound.kwargs)  # private
print("OpenAI:   ", body["tools"], "| API:",
      "Responses" if "input" in body else "Chat Completions")

claude = ChatAnthropic(model="claude-opus-5-5",
                       api_key="placeholder")
search = {"type": "web_search_20260318", "name": "web_search",
          "max_uses": 3, "allowed_domains": ["cpsc.gov"]}
body = claude._get_request_payload(ASK, **claude.bind_tools(
    [search]).kwargs)
print("Anthropic:", body["tools"][0]["type"], "| unchanged:",
      body["tools"][0] == search)

agent = create_agent(openai, [*make_tools(names=("get_order",)),
                              {"type": "web_search"}])
node = agent.nodes["tools"].bound          # the ToolNode
print("tools node runs:", list(node.tools_by_name))
