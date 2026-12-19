"""Tokens and cost per model, collected by one callback."""
import larch
from langchain_core.callbacks import get_usage_metadata_callback
from larch.cost import cost_by_model
from larch.models import get_model

larch.reset()
cheap = get_model(model_name="larch-sim-1-mini")
strong = get_model(model_name="larch-sim-1-pro")
with get_usage_metadata_callback() as tally:
    cheap.invoke("Where is my order LL-12006?")
    cheap.invoke("What is your return policy?")
    strong.invoke("My stove from LL-10423 arrived broken.")
for name, usage in tally.usage_metadata.items():
    print(f"{name:18}{usage['input_tokens']:5} in"
          f"{usage['output_tokens']:5} out")
print(f"USD {cost_by_model(tally.usage_metadata):.6f}")
