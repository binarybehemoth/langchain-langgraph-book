"""Correcting a fact, erasing a customer, checking the store."""
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
maya = ("customers", "1")
store.put(maya, "profile", {"last_order": "LL-10423",
                            "boot_size": 41})
for n in range(12):                         # twelve single facts
    store.put(maya + ("facts",), f"fact-{n}", {"text": "..."})

old = store.get(maya, "profile").value      # a correction
store.put(maya, "profile", {**old, "boot_size": 42})
print("corrected:", store.get(maya, "profile").value)


def erase(store, prefix, limit=10) -> int:
    for item in store.search(prefix, limit=limit):
        store.delete(item.namespace, item.key)
    return len(store.search(prefix, limit=1_000_000))


print("left, limit 10:", erase(store, maya))
print("left, limit 1000:", erase(store, maya, 1000),
      "| profile:", store.get(maya, "profile"))
print("namespaces:", store.list_namespaces(prefix=maya))
