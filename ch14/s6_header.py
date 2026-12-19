"""What the header line buys, and how a reader drops it."""
from larch.show import table

from ch14.s5_experiment import measure
from ch14.split import body, handbook_chunks

rows = [{"size": size, "header": context,
         **measure(handbook_chunks(size, size // 8,
                                   context=context))}
        for size in (200, 800) for context in (False, True)]
columns = ["size", "header", "doc@4", "fact@4", "tok/q", "stale"]
table(rows, columns, floatfmt=".3f")
chunk = handbook_chunks()[3]
print(chunk.page_content.splitlines()[0], "|", body(chunk)[:16])
