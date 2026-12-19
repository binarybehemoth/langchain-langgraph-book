"""An extra field passed on purpose, and a typo by accident."""
import warnings

from langchain_openai import ChatOpenAI

KEY = "sk-placeholder"
gpt = ChatOpenAI(model="gpt-6-luna", api_key=KEY,
                 model_kwargs={"prompt_cache_key": "ll-support"})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    typo = ChatOpenAI(model="gpt-6-luna", api_key=KEY,
                      temprature=0)                     # sic
print(str(caught[0].message).split("\n")[0])
for model in (gpt, typo):               # private: only to look
    sent = model._get_request_payload("Where is LL-12006?")
    print({k: v for k, v in sent.items() if k != "messages"
           and k != "model"})
