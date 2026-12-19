"""Few-shot examples as message pairs, and what they cost."""
from langchain_core.prompts import (
    ChatPromptTemplate, FewShotChatMessagePromptTemplate)
from larch import tokens
from larch.shop import gold

LABELS = sorted({t.category for t in gold.tickets})  # 8 labels
SHOTS = [("The Spark 2 igniter stopped clicking.", "defect"),
         ("My parcel has not moved for 8 days.", "delivery")]
pair = ChatPromptTemplate.from_messages(
    [("human", "{ticket}"), ("ai", "{label}")])
prompt = ChatPromptTemplate.from_messages([
    ("system", "Label the ticket with one of: {labels}."),
    FewShotChatMessagePromptTemplate(     # 2 examples, 4 messages
        examples=[{"ticket": t, "label": lb} for t, lb in SHOTS],
        example_prompt=pair),
    ("human", "{ticket}")])
messages = prompt.invoke({"labels": ", ".join(LABELS),
                          "ticket": "Can I swap the boots?"}
                         ).to_messages()
print(" ".join(m.type for m in messages), "| tokens:",
      tokens.count_messages([messages[0], messages[-1]]), "->",
      tokens.count_messages(messages))
