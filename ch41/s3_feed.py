"""The table of 41.3: every channel class fed by hand with one
write, then two, then none, as apply_writes calls update()."""
import operator

from langgraph.channels import (
    AnyValue, BinaryOperatorAggregate, DeltaChannel,
    EphemeralValue, LastValue, LastValueAfterFinish,
    NamedBarrierValue, NamedBarrierValueAfterFinish, Topic,
    UntrackedValue)
from langgraph.errors import InvalidUpdateError

def concat(text: str, writes: list) -> str:     # a batch reducer
    return text + "".join(writes)

NAMES = {"a", "b", "c"}
CHANNELS = {
    "LastValue": LastValue(str),
    "BinaryOperatorAggregate":
        BinaryOperatorAggregate(str, operator.add),
    "DeltaChannel": DeltaChannel(concat, str),
    "EphemeralValue": EphemeralValue(str),
    "EphemeralValue(guard=False)":
        EphemeralValue(str, guard=False),
    "UntrackedValue": UntrackedValue(str),
    "AnyValue": AnyValue(str),
    "Topic": Topic(str),
    "Topic(accumulate=True)": Topic(str, accumulate=True),
    "NamedBarrierValue": NamedBarrierValue(str, NAMES),
    "NamedBarrierValueAfterFinish":
        NamedBarrierValueAfterFinish(str, NAMES),
    "LastValueAfterFinish": LastValueAfterFinish(str),
}

print(f"{'class':29}{'one':6}{'two':12}{'none':12}finish  saved")
for name, channel in CHANNELS.items():
    channel.key = "k"
    seen = []
    for writes in (["a"], ["b", "c"], []):
        try:              # the engine skips empty, quiet channels
            if writes or channel.is_available():
                channel.update(writes)
            seen.append(repr(channel.get())
                        if channel.is_available() else "-")
        except InvalidUpdateError:
            seen.append("error")
    finished = channel.finish() and channel.is_available()
    saved = channel.checkpoint()
    empty = type(saved).__name__ == "object"     # MISSING
    saved = "-" if empty else repr(saved)
    print(f"{name:29}{seen[0]:6}{seen[1]:12}{seen[2]:12}"
          f"{str(finished):8}{saved}")
