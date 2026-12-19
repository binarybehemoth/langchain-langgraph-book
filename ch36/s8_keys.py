"""Every failure of Table 36.1 with its defense, without and with
the idempotency key: refunds and emails afterwards (about 15 s)."""
from larch.show import table

from ch36.failures import FAILURES

rows = []
for failure, run in FAILURES.items():
    no_key, _ = run(defense=True, key=False)
    refunds, emails = run(defense=True, key=True)
    rows.append([failure, no_key, refunds, emails])
table(rows, ["failure", "no key", "key", "emails"])
