"""Figure of 47.5: the path of the two stuck parcels."""
from larch import draw

names = ["clock", "watcher", "parcels", "inbox", "carrier"]
events = [
    ("clock", "07:00", "watcher"),
    ("watcher", "2 stuck", "parcels"),
    ("parcels", "ask 2 emails", "inbox"),
    ("carrier", "scan of 11958", "parcels"),
    ("parcels", "drop 11958", "inbox"),
    ("inbox", "approve 12006", "parcels"),
    ("parcels", "email to Sofia"),
]
print(draw.lanes(events, names))
