"""What the user waits for: the first piece or the whole reply."""
import larch
from larch import clock
from larch.models import scripted

larch.reset()
reply = " ".join(["It is at the Salt Lake City hub."] * 30)
times = [clock.elapsed() for piece in
         scripted(reply).stream("Where is my order LL-12006?")
         if piece.text]
print(f"{len(times)} pieces: the first after {times[0]:.2f} s,"
      f" the last after {times[-1]:.2f} s")
