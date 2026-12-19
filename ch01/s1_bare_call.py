import larch
from larch import clock, shop
from larch.models import get_model
from larch.show import show

larch.reset()
model = get_model()                 # the simulated assistant
reply = model.invoke("Where is my order LL-12006?")
show(reply)

parcel = shop.track_shipment("LL-12006")    # the shop's record
print("today:", clock.today())
for key in ("status", "eta", "late", "days_since_last_event"):
    print(f"shop:  {key} = {parcel[key]}")
