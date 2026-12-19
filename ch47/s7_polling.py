"""A model asked every five minutes which parcels are stuck."""
import json

from larch import shop, tokens
from larch.cost import price

rows = shop.default().query(
    "SELECT s.order_id, s.carrier, s.eta, max(e.time) AS last"
    " FROM shipments s JOIN shipment_events e USING (order_id)"
    " WHERE s.delivered_at IS NULL GROUP BY s.order_id")
prompt = tokens.count(json.dumps(rows))     # the parcels as JSON
reply = 60                                  # tokens, assumed
calls = 12 * 24 * 30                        # every 5 min, 30 days
print(f"{len(rows)} parcels: {prompt:,} tokens; {calls:,} calls")
for model in ("larch-sim-1", "claude-sonnet-5-5"):
    usd_in, usd_out = price(model)          # USD per million
    usd = calls * (prompt * usd_in + reply * usd_out) / 1e6
    print(f"{model:18} USD {usd:7,.2f} a month")
