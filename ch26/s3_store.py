"""The store's five operations."""
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
maya = ("customers", "1", "facts")          # like a folder path
store.put(maya, "boots", {"text": "Size 41 in boots."})
store.put(maya, "drop", {"text": "Leave parcels next door."})
store.put(("customers", "2", "facts"), "boots", {"text": "44"})

item = store.get(maya, "boots")
print(item.namespace, item.key, item.value)
hits = store.search(("customers", "1"))     # a prefix
print("search:", [i.key for i in hits])
print("namespaces:", store.list_namespaces(max_depth=2))
store.put(maya, "boots", {"size": 42})      # replaces the item
print("after put:", store.get(maya, "boots").value)
store.delete(maya, "drop")
print("after delete:", store.get(maya, "drop"))
