"""What eight imports from old tutorials do with LangChain 1.7."""
import warnings

OLD = ["langchain.chains import LLMChain",
       "langchain.prompts import ChatPromptTemplate",
       "langchain.memory import ConversationBufferMemory",
       "langchain.agents import AgentExecutor",
       "langchain.chat_models import ChatOpenAI",
       "langchain_core.pydantic_v1 import BaseModel",
       "langchain_classic.chains import LLMChain",
       "langchain_community.document_loaders import PyPDFLoader"]
for line in OLD:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            exec(f"from {line}", {})
            result = "imports"
        except ImportError as error:
            result = type(error).__name__
    print(line.replace(" import ", ".").ljust(45), result)
    for w in caught:
        text = str(w.message).split(" and ")[0]
        print(f"    {w.category.__name__}: {text}")
