import larch
from larch.models import get_model
from larch.shop import handbook
from larch.show import show

larch.reset()
model = get_model(seed=0)            # errs at documented rates
for question in ("How many days do I have to return an item?",
                 "I found the same tent cheaper on another "
                 "website. Will you match their price?"):
    reply = model.invoke(question)   # no context, no tools
    show([("human", question), reply], usage=True)

policy = handbook.get("hb-001").text     # the current policy
rule = handbook.snippet(policy, "return within").split(". ")[0]
print("hb-001:", rule)
