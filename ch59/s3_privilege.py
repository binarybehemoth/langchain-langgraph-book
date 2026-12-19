"""Four designs with fewer rights, measured (about 80 s)."""
from larch.show import table

from ch59.measure import HEAD, score

designs = ("own address", "both", "reader", "two desks")
table([score(design) for design in designs], HEAD)
