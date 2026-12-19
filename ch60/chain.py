"""An audit log in which a changed record shows (Chapter 60)."""
import hashlib
import json

from larch import clock

__all__ = ["ChainLog", "first_break"]


class ChainLog:
    """Each record carries the hash of the one before it."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, event: dict) -> None:
        before = self.records[-1]["hash"] if self.records else ""
        record = {"at": f"{clock.now():%Y-%m-%d %H:%M:%S}",
                  "event": event, "before": before}
        record["hash"] = _digest(record)
        self.records.append(record)


def _digest(record: dict) -> str:
    fields = {k: v for k, v in record.items() if k != "hash"}
    text = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def first_break(records: list[dict]) -> int | None:
    """The number of the first record that does not fit."""
    before = ""
    for number, record in enumerate(records):
        if (record["before"] != before
                or record["hash"] != _digest(record)):
            return number
        before = record["hash"]
    return None
