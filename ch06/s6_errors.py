"""Five failures over HTTP, the exceptions they raise, retries."""
import larch
from langchain_core.exceptions import ModelError
from langchain_openai import ChatOpenAI
from larch import wire
from larch.models import echo

faults = [wire.Fault(at=1, status=429),
          wire.Fault(at=2, status=500),
          wire.Fault(at=3, delay=30.0),
          wire.Fault(at=4, cut_stream_after=3)]
larch.reset()
with wire.serve(echo(context_window=40), port=21062,
                faults=faults) as srv:
    llm = ChatOpenAI(model="larch-sim-1", api_key="larch",
                     base_url=srv.base_url, timeout=0.5,
                     max_retries=0)             # see every fault
    q = "Where is LL-12006?"
    for call in (llm.invoke, llm.invoke, llm.invoke,
                 lambda x: list(llm.stream(x)),
                 lambda x: llm.invoke(x * 20)):     # overflow
        try:
            call(q)
        except ModelError as e:
            _sdk, core = type(e).__bases__  # two parent classes
            print(f"{type(e).__name__:28}{core.__name__:22}"
                  f"{e.is_retryable}")


def retryable(error):                  # the standard flag decides
    return getattr(error, "is_retryable", False)


faults = [wire.Fault(at=1, status=429, retry_after=0.2),
          wire.Fault(at=3, status=503),
          wire.Fault(at=5, status=400)]
with wire.serve(echo(), port=21063, faults=faults) as srv:
    kw = dict(model="larch-sim-1", api_key="larch",
              base_url=srv.base_url, timeout=5)
    ChatOpenAI(**kw, max_retries=2).invoke(q)   # the SDK retries
    safe = ChatOpenAI(**kw, max_retries=0).with_retry(
        retry_if_exception_type=retryable, stop_after_attempt=3,
        exponential_jitter_params={"initial": 0.2})
    for _ in range(2):
        try:
            print(safe.invoke(q).text)
        except ModelError as e:
            print(type(e).__name__)
print("statuses:", [line.split()[-1] for line in srv.log])
