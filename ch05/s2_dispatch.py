"""Four broken tool calls through the hand-written dispatcher."""
from ch05.s2_by_hand import dispatch

for name, arguments in [
        ("cancel_order", '{"order_id": "LL-12006"}'),  # no tool
        ("get_order", '{"order_id": "LL-12006"'),      # no }
        ("get_order", '{"order": "LL-12006"}'),        # bad key
        ("get_order", '{"order_id": "LL-99999"}')]:    # no order
    call = {"id": "call_1",
            "function": {"name": name, "arguments": arguments}}
    print(dispatch(call)["content"])
