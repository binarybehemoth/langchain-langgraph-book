"""Routing a question to its source with a keyword classifier."""
from larch.sim import router_model

TESTS = {
    "handbook": ["What is your return policy?",
                 "How long is the warranty on packs?",
                 "Do you ship to Canada?",
                 "Can I exchange worn shoes?"],
    "database": ["How many orders were delivered late in July?",
                 "What is the average order total per country?",
                 "How many customers joined in 2026?",
                 "Which carrier lost the most parcels?"],
    "tracking": ["Where is my order LL-12006?",
                 "My parcel LL-10877 is torn. What now?",
                 "Can I still change the address of LL-12940?",
                 "When will my order arrive?"],
    "catalog": ["Which tents do you sell under USD 300?",
                "Recommend a stove for two people.",
                "Is the Trailbeam 300 waterproof?",
                "Do you have boots in size 12?"]}


def words(**labels):                 # label -> keywords, by stem
    return {k: v.split() for k, v in labels.items()}


THREE = words(
    handbook="policy return warranty shipping exchange fee rule",
    database="many average total count month year july late "
             "delivered customers joined carrier lost most",
    tracking="order parcel arrive address status where")
FOUR = {**THREE, **words(catalog="tent stove boots headlamp sell "
                         "price under recommend waterproof size")}
for name, labels in (("three", THREE), ("four", FOUR)):
    router = router_model(labels)
    got = {q: router.invoke(q).text
           for qs in TESTS.values() for q in qs}
    right = sum(got[q] == want
                for want, qs in TESTS.items() for q in qs)
    print(f"{name} labels: {right} of 16 right; catalog ->",
          sorted({got[q] for q in TESTS["catalog"]}))
