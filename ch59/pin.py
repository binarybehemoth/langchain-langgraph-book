"""Pin what a tool server told you about its tools (ch59.pin)."""
import hashlib
import json


def fingerprint(tools) -> dict[str, str]:
    """A short hash of each tool's name, text and arguments."""
    prints = {}
    for t in tools:
        seen = json.dumps([t.name, t.description, t.args],
                          sort_keys=True)
        digest = hashlib.sha256(seen.encode()).hexdigest()
        prints[t.name] = digest[:12]
    return prints


def changes(pinned: dict[str, str], tools) -> dict[str, set]:
    """What differs from the fingerprints you reviewed."""
    now = fingerprint(tools)
    return {"changed": {n for n in now.keys() & pinned.keys()
                        if now[n] != pinned[n]},
            "new": now.keys() - pinned.keys(),
            "gone": pinned.keys() - now.keys()}
