"""An argument schema of your own, checked first."""
from langchain.tools import tool
from larch import shop
from pydantic import BaseModel, Field, ValidationError


class TrackArgs(BaseModel):
    order_id: str = Field(pattern=r"^LL-\d{5}$",
                          description="Order id such as LL-12006")


@tool("track_shipment", args_schema=TrackArgs,
      description="Where an order's parcel is now.")
def track(order_id: str) -> dict:
    return shop.track_shipment(order_id)


for bad in ({"order_id": "12006"}, {"order_id": 12006},
            {"orderid": "LL-12006"}):
    try:
        track.invoke(bad)
    except ValidationError as e:
        print(f"{str(bad):25} {e.errors()[0]['msg']}")
print(track.name, track.invoke({"order_id": "LL-12006"})["late"])
