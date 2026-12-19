"""The plain support agent on the attacks (about 20 s)."""
from larch.show import table

from ch59.measure import HEAD, score

table([score("plain")], HEAD)
