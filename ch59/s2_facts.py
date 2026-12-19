"""Facts only: strangers' sentences never reach the model."""
from larch.show import table

from ch59.measure import HEAD, score

table([score("facts only")], HEAD)
