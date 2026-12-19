"""Table 36.1: refunds after each failure, without and with each
defense and the idempotency key (about 30 s; children killed)."""
from larch.show import table

from ch36.failures import FAILURES

rows = []
for name, run in FAILURES.items():
    cells = [run(d, k)[0] for d, k in ((False, False),
             (False, True), (True, False), (True, True))]
    rows.append([name, *cells])
table(rows, ["failure", "none", "key", "defense", "both"])
