import json
import textwrap
from typing import get_args

from langchain_core.utils.function_calling import (
    convert_to_openai_tool)
from larch import tokens
from larch.shop import gold

from ch09.triage import Category, Triage

labels = sorted({t.category for t in gold.tickets})
print("gold labels match:", labels == sorted(get_args(Category)))
tool = convert_to_openai_tool(Triage)      # what the model reads
print(textwrap.fill(json.dumps(tool["function"]), 66))
bare = json.loads(json.dumps(tool), object_hook=lambda d: {
    k: v for k, v in d.items() if k != "description"})
print("tokens:", tokens.count_tools([tool]), "with descriptions,",
      tokens.count_tools([bare]), "without")
