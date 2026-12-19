"""What the default serializer brings back, and what it refuses."""
import enum
from dataclasses import dataclass
from datetime import datetime

from langchain.messages import AIMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

import larch
from larch import shop
from larch.show import table


class Line(BaseModel):                  # a Pydantic model
    sku: str
    price: float


@dataclass
class Parcel:                           # a dataclass
    tracking: str


class Stage(enum.Enum):                 # an enum
    LOOKUP = "lookup"


larch.reset()
plain = JsonPlusSerializer()            # what the savers use
strict = JsonPlusSerializer(allowed_msgpack_modules=None)
rows = []
values = (AIMessage("Refunded."), Line(sku="STV-3310", price=54),
          Parcel("PP2090125887"), datetime(2026, 12, 1, 9),
          Stage.LOOKUP, ("LL-10423",))
for value in values:
    data = plain.dumps_typed(value)     # ("msgpack", b"...")
    rows.append([type(value).__name__, data[0],
                 type(plain.loads_typed(data)).__name__,
                 type(strict.loads_typed(data)).__name__])
table(rows, ["value", "stored as", "back", "back, strict"])
for value in (lambda state: state, shop.open()):
    try:
        plain.dumps_typed(value)
    except TypeError as e:
        print(type(e).__name__, e)
