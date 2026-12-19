"""Record a model's HTTP traffic once, then replay it (tests)."""
import tempfile
from pathlib import Path

import pytest
import vcr
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from larch import wire
from larch.shop.tools import make_tools
from vcr.errors import CannotOverwriteExistingCassetteException

KEY = "test-key-made-up-here"          # set by the test, not real
URL = "http://127.0.0.1:21490/v1"      # the provider's address
ASK = "Where is my order LL-12006? sofia.brandt@mailhaven.example"
HIDE = ["authorization", "user-agent", "x-stainless-os",
        "x-stainless-arch", "x-stainless-runtime-version"]


def ask(question):
    model = ChatOpenAI(model="larch-sim-1", api_key=KEY,
                       base_url=URL, max_retries=0)
    tools = make_tools(names=["get_order", "track_shipment"])
    out = create_agent(model, tools).invoke(
        {"messages": [("user", question)]})
    return [c["name"] for m in out["messages"]
            for c in getattr(m, "tool_calls", [])]


@pytest.fixture
def vcr_config():                      # read by pytest-recording
    return {"filter_headers": HIDE,
            "match_on": ["method", "path", "body"]}


@pytest.fixture
def provider(record_mode):
    if record_mode == "none":          # replay: nothing listens
        yield
    else:                              # record from the stand-in
        with wire.serve(port=21490):
            yield


@pytest.mark.vcr
def test_late_parcel(provider):
    assert ask(ASK) == ["track_shipment"]


@pytest.mark.vcr
@pytest.mark.default_cassette("test_late_parcel")
def test_a_changed_request_is_refused(provider):
    with pytest.raises(CannotOverwriteExistingCassetteException):
        ask(ASK + " Please hurry.")


@pytest.mark.parametrize("hide, on_tape", [(HIDE, False),
                                           ([], True)])
def test_the_filter_keeps_the_key_off(hide, on_tape):
    with tempfile.TemporaryDirectory() as folder:  # deleted after
        tape = Path(folder, "tape.yaml")
        recorder = vcr.VCR(filter_headers=hide)
        with wire.serve(port=21490), recorder.use_cassette(tape):
            ask(ASK)
        assert (KEY in tape.read_text("utf-8")) is on_tape


if __name__ == "__main__":
    from ch49.check import check
    check(__file__)
