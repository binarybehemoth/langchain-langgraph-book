"""A Pregel in 150 lines: channels, super-steps, checkpoints."""
import copy
from typing import get_origin, get_type_hints

START = "__start__"
MISSING = object()                # what an empty channel holds

class InvalidUpdateError(Exception): pass
class GraphRecursionError(RecursionError): pass

class LastValue:
    """A plain key: at most one write per step."""
    def __init__(self, key):
        self.key, self.value = key, MISSING
    def update(self, values):     # True when the channel changed
        if len(values) > 1:
            raise InvalidUpdateError(
                f"At key '{self.key}': Can receive only one "
                "value per step.")
        if values:
            self.value = values[0]
        return bool(values)

class Trigger(LastValue):
    """An edge: full for one step after any writes, then empty."""
    def update(self, values):     # emptying is a change too
        changed = bool(values) or self.value is not MISSING
        self.value = None if values else MISSING
        return changed

class Reducer(LastValue):
    """A key with a reducer: every write is folded in."""
    def __init__(self, key, reducer, empty):
        self.key, self.reducer, self.value = key, reducer, empty
    def update(self, values):
        for value in values:
            self.value = self.reducer(self.value, value)
        return bool(values)

class MiniPregel:
    def __init__(self, channels, nodes):
        self.channels = channels  # name -> channel
        self.nodes = nodes        # name -> (function, triggers)
        self.versions = {}        # channel -> version number
        self.seen = {}            # node -> versions it last read
        self.step, self.history = -1, []

    def read(self):
        """The state: every full channel except the edges."""
        return {k: c.value for k, c in self.channels.items()
                if c.value is not MISSING
                and not isinstance(c, Trigger)}

    def plan(self):
        """Due: a node with a full trigger newer than it saw."""
        due = []
        for name, (_, triggers) in sorted(self.nodes.items()):
            seen = self.seen.get(name, {})
            if any(self.channels[t].value is not MISSING
                   and self.versions.get(t, 0) > seen.get(t, 0)
                   for t in triggers):
                due.append(name)
        return due

    def execute(self, due):
        """Each due node runs on its own copy of one snapshot."""
        state = self.read()
        return {name: self.nodes[name][0](copy.deepcopy(state))
                for name in due}

    def update(self, results):
        """Apply all writes at once, in node-name order."""
        new = max(self.versions.values(), default=0) + 1
        grouped = {key: [] for key in self.channels}
        for name in sorted(results):
            self.seen[name] = {t: self.versions.get(t, 0)
                               for t in self.nodes[name][1]}
            for key, value in results[name].items():
                if key in grouped:        # unknown: dropped
                    grouped[key].append(value)
        for key, values in grouped.items():
            if self.channels[key].update(values):
                self.versions[key] = new
        self.step += 1
        self.save()

    def run(self, input=None, limit=25):
        """invoke(): write the input, or go on from here."""
        if input is not None:
            self.update({START: self.nodes[START][0](input)})
        stop = self.step + limit
        while True:
            if self.step >= stop:     # checked before the plan
                raise GraphRecursionError(
                    f"Recursion limit of {limit} reached without "
                    "hitting a stop condition.")
            due = self.plan()
            if not due:
                return self.read()
            self.update(self.execute(due))

    def save(self):
        """A checkpoint: values, versions, who has seen what."""
        self.history.append(copy.deepcopy({
            "step": self.step, "versions": self.versions,
            "seen": self.seen, "values": {
                k: c.value for k, c in self.channels.items()
                if c.value is not MISSING}}))

    def load(self, checkpoint):
        """Put a checkpoint back: plan() knows what is next."""
        saved = copy.deepcopy(checkpoint)
        for key, chan in self.channels.items():
            chan.value = saved["values"].get(key, MISSING)
        self.versions = saved["versions"]
        self.seen, self.step = saved["seen"], saved["step"]
        return self

def wire(name, function, edges):
    """The node, plus a write to each trigger its edges name."""
    def node(state):
        writes = dict(function(state) or {})
        for source, router in edges:
            if source == name:        # a router sees the writes
                writes["to:" + router(state | writes)] = None
        return writes
    return node

class Graph:
    """The StateGraph calls the next listing needs."""
    def __init__(self, schema):
        self.schema, self.nodes, self.edges = schema, {}, []
    def add_node(self, name, function):
        self.nodes[name] = function
    def add_edge(self, source, target):
        self.edges.append((source, lambda state: target))
    def add_conditional_edges(self, source, router, path=None):
        self.edges.append((source, router))

    def compile(self):
        """One channel per key and per node, as compile() does."""
        channels = {}
        nodes = {START: (wire(START, dict, self.edges), [])}
        hints = get_type_hints(self.schema, include_extras=True)
        for key, hint in hints.items():
            extra = getattr(hint, "__metadata__", ())
            if extra and callable(extra[-1]):    # Annotated[T, f]
                empty = (get_origin(hint.__origin__)
                         or hint.__origin__)()
                channels[key] = Reducer(key, extra[-1], empty)
            else:
                channels[key] = LastValue(key)
        for name, function in self.nodes.items():
            trigger = "to:" + name
            channels[trigger] = Trigger(trigger)
            node = wire(name, function, self.edges)
            nodes[name] = (node, [trigger])
        return MiniPregel(channels, nodes)

