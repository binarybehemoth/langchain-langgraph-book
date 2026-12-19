"""The task of Chapter 5: one question, two tools, one check."""
from larch import shop

QUESTION = "Where is my order LL-12006?"
TOOL_NAMES = ("get_order", "track_shipment")
SYSTEM = ("You are the shop assistant of Larch & Lantern. "
          "Use the tools to look up orders and parcels; never "
          "answer from memory.")

def must_say() -> list[str]:
    """What a right answer must contain, read from the shop."""
    parcel = shop.track_shipment("LL-12006")
    return [parcel["carrier"],
            f"{parcel['days_since_last_event']} days"]

def passes(answer: str) -> bool:
    return all(text in answer for text in must_say())

if __name__ == "__main__":
    print(must_say(), passes("Your order is on its way."))
