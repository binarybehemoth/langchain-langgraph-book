"""Tests of larch.clock, larch.tokens and larch.models.

Every behavior is checked through the real LangChain and
LangGraph entry points: invoke, stream, batch, the async twins,
bind_tools, with_structured_output, create_agent (with tools,
ToolStrategy, ProviderStrategy and middleware), a hand-built
StateGraph with ToolNode, callbacks, caching, rate limiting,
retries and fallbacks.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Literal

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
)
from langchain.agents.structured_output import (
    ProviderStrategy,
    ToolStrategy,
)
from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelRateLimitError,
)
from langchain_core.globals import set_llm_cache
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

import larch
from larch import clock, tokens
from larch.models import (
    PolicyChatModel,
    ScriptExhausted,
    call,
    echo,
    get_model,
    say,
    scripted,
    think,
)
from larch.sim import summarizer_model


@pytest.fixture(autouse=True)
def fresh_world():
    larch.reset()
    yield
    set_llm_cache(None)


@tool
def get_order(order_id: str) -> dict:
    """Look up an order by its id."""
    return {"order_id": order_id, "status": "delivered",
            "total": 54.0}


@tool
def refund_order(order_id: str, amount: float,
                 reason: str) -> dict:
    """Refund money on an order."""
    return {"order_id": order_id, "amount": amount,
            "status": "issued"}


class OrderSummary(BaseModel):
    """A short summary of an order."""

    order_id: str = Field(description="The order id")
    status: str


class Ticket(TypedDict):
    """A support ticket."""

    subject: str
    priority: Literal["low", "normal", "high"]


TICKET_SCHEMA = {
    "title": "Verdict",
    "description": "A grade.",
    "type": "object",
    "properties": {"score": {"type": "number"},
                   "reason": {"type": "string"}},
    "required": ["score", "reason"],
}


def recorder() -> tuple[PolicyChatModel, list]:
    """A model that records every Turn and answers 'ok'."""
    seen: list = []

    def policy(turn):
        seen.append(turn)
        return "ok"

    return PolicyChatModel(policy=policy), seen


def merge(chunks):
    total = chunks[0]
    for c in chunks[1:]:
        total = total + c
    return total


# ---------------------------------------------------------------
# clock
# ---------------------------------------------------------------


def test_clock_starts_on_tuesday_morning():
    assert str(clock.now()) == "2026-12-01 09:00:00"
    assert clock.now().strftime("%A") == "Tuesday"
    assert str(clock.today()) == "2026-12-01"


def test_clock_advance_sleep_reset_and_timer(capsys):
    clock.advance(30)
    assert clock.elapsed() == 30
    with clock.timer("work") as t:
        clock.sleep(1.5)
    assert t.seconds == pytest.approx(1.5)
    assert "work: 1.50 s (virtual)" in capsys.readouterr().out
    with pytest.raises(ValueError):
        clock.advance(-1)
    clock.reset()
    assert clock.elapsed() == 0


def test_clock_real_delay_is_scaled(monkeypatch):
    t = clock.Timer()
    clock.sleep(1.0, real=True, scale=0.01)  # 10 ms
    assert t.real_seconds >= 0.009
    monkeypatch.setenv("LARCH_REAL_DELAY", "1")
    assert clock.real_delays()
    t = clock.Timer()
    clock.sleep(0.5, scale=0.02)
    assert t.real_seconds >= 0.009
    assert clock.elapsed() == pytest.approx(1.5)


def test_clock_is_thread_safe_and_async():
    def work():
        for _ in range(1000):
            clock.advance(0.001)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert clock.elapsed() == pytest.approx(8.0)

    async def main():
        await asyncio.gather(
            *(clock.asleep(0.5) for _ in range(4)))

    asyncio.run(main())
    assert clock.elapsed() == pytest.approx(10.0)


# ---------------------------------------------------------------
# tokens
# ---------------------------------------------------------------


def test_token_rule_examples():
    assert tokens.count("") == 0
    assert tokens.count("the tent") == 2
    assert tokens.count("conversation") == 3   # 12 letters / 4
    assert tokens.count("refund") == 1         # up to 6 letters
    assert tokens.count("LL-10423") == 4       # LL, -, 104, 23
    assert tokens.count("USD 54.00?") == 5
    assert tokens.pieces("conversation") == ["conv", "ersa",
                                             "tion"]
    text = "Where is my order LL-10423? It was due on Monday."
    assert tokens.count(text) == len(tokens.pieces(text))


def test_count_messages_adds_overhead_and_tools():
    msgs = [SystemMessage("Be brief."), HumanMessage("Hi")]
    assert tokens.count_messages(msgs) == (4 + 3) + (4 + 1)
    with_tools = tokens.count_messages(msgs, tools=[get_order])
    assert with_tools > tokens.count_messages(msgs)
    ai = AIMessage("", tool_calls=[call("get_order",
                                        order_id="LL-10423")])
    assert tokens.count_messages([ai]) > 4
    assert tokens.count_messages("hello") == 5


# ---------------------------------------------------------------
# invoke, metadata, ids, latency
# ---------------------------------------------------------------


def test_invoke_carries_usage_metadata_and_stable_id():
    model = scripted("Hello there, friend.", loop=True)
    msg = model.invoke("Hi")
    assert isinstance(msg, AIMessage)
    assert msg.content == "Hello there, friend."
    assert msg.usage_metadata == {"input_tokens": 5,
                                  "output_tokens": 5,
                                  "total_tokens": 10}
    assert msg.response_metadata["model_name"] == "larch-sim-1"
    assert msg.response_metadata["finish_reason"] == "stop"
    assert msg.response_metadata["model_provider"] == "larch"
    assert msg.id.startswith("larch-")
    again = model.invoke("Hi")
    assert again.id == msg.id
    assert model.invoke("Hello").id != msg.id


def test_each_call_advances_the_clock_by_its_latency():
    model = scripted("one two three four five six", loop=True,
                     tokens_per_second=10, first_token_delay=0.5)
    model.invoke("go")
    assert clock.elapsed() == pytest.approx(0.5 + 6 / 10)


def test_stream_word_chunks_merge_to_the_invoke_result():
    model = scripted("Your order ships today.", loop=True)
    full = model.invoke("When?")
    chunks = list(model.stream("When?"))
    assert [c.content for c in chunks[:-1]] == [
        "Your", " order", " ships", " today."]
    last = chunks[-1]
    assert last.chunk_position == "last"
    assert last.usage_metadata == full.usage_metadata
    merged = merge(chunks)
    assert merged.content == full.content
    assert merged.usage_metadata == full.usage_metadata
    assert merged.id == full.id
    assert merged.response_metadata["finish_reason"] == "stop"


def test_stream_tool_calls_as_tool_call_chunks():
    model = scripted(call("get_order", order_id="LL-10423"),
                     loop=True)
    bound = model.bind_tools([get_order])
    full = bound.invoke("status of LL-10423")
    chunks = list(bound.stream("status of LL-10423"))
    assert any(c.tool_call_chunks for c in chunks)
    merged = merge(chunks)
    assert merged.tool_calls == full.tool_calls
    assert full.tool_calls[0]["id"].startswith("call_")
    assert full.response_metadata["finish_reason"] == "tool_calls"
    elapsed = clock.elapsed()
    assert elapsed == pytest.approx(2 * model._latency(full))


def test_batch_and_async_entry_points():
    model = echo()
    a, b = model.batch(["I need a tent", "Is it in stock?"])
    assert a.content == "You said: you need a tent"
    assert b.content == "You asked: is it in stock?"

    async def main():
        one = await model.ainvoke("I need a tent")
        parts = [c async for c in model.astream("I need a tent")]
        many = await model.abatch(["I need a tent", "Hi"])
        return one, parts, many

    one, parts, many = asyncio.run(main())
    assert one.content == a.content and one.id == a.id
    assert merge(parts).content == a.content
    assert len(parts) > 2
    assert many[0].content == a.content


def test_astream_events_reports_stream_events():
    model = echo()

    async def main():
        return [e["event"] async for e in model.astream_events(
            "I need a tent", version="v2")]

    events = asyncio.run(main())
    assert events[0] == "on_chat_model_start"
    assert "on_chat_model_stream" in events
    assert events[-1] == "on_chat_model_end"


# ---------------------------------------------------------------
# bind_tools and tool_choice
# ---------------------------------------------------------------


def test_bind_tools_accepts_every_tool_form():
    model, seen = recorder()

    def lookup(sku: str) -> str:
        """Look up a product by SKU."""
        return sku

    as_dict = {"type": "function", "function": {
        "name": "ping", "description": "Ping.",
        "parameters": {"type": "object", "properties": {}}}}
    model.bind_tools([get_order, lookup, OrderSummary, Ticket,
                      as_dict]).invoke("hi")
    assert seen[0].tool_names == [
        "get_order", "lookup", "OrderSummary", "Ticket", "ping"]
    assert seen[0].tool_choice is None


@pytest.mark.parametrize("choice, expected", [
    ("any", "any"), ("required", "any"), (True, "any"),
    ("auto", "auto"), ("none", "none"),
    ("get_order", "get_order"),
    ({"type": "function", "function": {"name": "get_order"}},
     "get_order"),
])
def test_tool_choice_spellings_are_normalized(choice, expected):
    model, seen = recorder()
    model.bind_tools([get_order, refund_order],
                     tool_choice=choice).invoke("hi")
    assert seen[0].tool_choice == expected


def test_unknown_tool_choice_is_an_error():
    with pytest.raises(ValueError, match="names no bound tool"):
        scripted("x").bind_tools([get_order], tool_choice="nope")


def test_forced_tool_and_parallel_tool_calls():
    model = scripted(
        {"order_id": "LL-10423"},
        [call("get_order", order_id="LL-1"),
         call("get_order", order_id="LL-2")],
        [call("get_order", order_id="LL-1"),
         call("get_order", order_id="LL-2")],
    )
    forced = model.bind_tools([get_order, refund_order],
                              tool_choice="get_order")
    msg = forced.invoke("go")
    assert msg.tool_calls[0]["name"] == "get_order"
    assert msg.tool_calls[0]["args"] == {"order_id": "LL-10423"}
    both = model.bind_tools([get_order]).invoke("go")
    assert len(both.tool_calls) == 2
    ids = {c["id"] for c in both.tool_calls}
    assert len(ids) == 2
    one = model.bind_tools([get_order],
                           parallel_tool_calls=False).invoke("go")
    assert len(one.tool_calls) == 1


def test_tool_choice_none_drops_tool_calls():
    model = scripted(call("get_order", order_id="LL-1"))
    msg = model.bind_tools([get_order],
                           tool_choice="none").invoke("go")
    assert msg.tool_calls == []


# ---------------------------------------------------------------
# structured output
# ---------------------------------------------------------------


@pytest.mark.parametrize("schema", [OrderSummary, Ticket,
                                    TICKET_SCHEMA])
def test_with_structured_output_function_calling(schema):
    data = {"OrderSummary": {"order_id": "LL-10423",
                             "status": "delivered"},
            "Ticket": {"subject": "Late", "priority": "high"},
            "Verdict": {"score": 0.5, "reason": "ok"}}
    name = getattr(schema, "__name__", "Verdict")
    model = scripted(data[name])
    out = model.with_structured_output(schema).invoke("go")
    if schema is OrderSummary:
        assert out == OrderSummary(**data[name])
    else:
        assert out == data[name]
    assert model.last_turn.forced_tool == name


@pytest.mark.parametrize("method", ["json_schema", "json_mode"])
def test_with_structured_output_json_methods(method):
    model = scripted({"order_id": "LL-1", "status": "shipped"})
    out = model.with_structured_output(
        OrderSummary, method=method).invoke("go")
    assert out == OrderSummary(order_id="LL-1", status="shipped")
    assert model.last_turn.response_format is not None
    assert model.last_turn.tools == []


def test_with_structured_output_include_raw():
    model = scripted({"order_id": "LL-1", "status": "shipped"},
                     {"wrong": 1})
    good = model.with_structured_output(
        OrderSummary, include_raw=True).invoke("go")
    assert isinstance(good["raw"], AIMessage)
    assert good["parsed"].order_id == "LL-1"
    assert good["parsing_error"] is None
    bad = model.with_structured_output(
        OrderSummary, include_raw=True).invoke("go")
    assert bad["parsed"] is None
    assert bad["parsing_error"] is not None


def test_scripted_string_json_becomes_forced_tool_args():
    model = scripted('{"order_id": "LL-9", "status": "lost"}')
    out = model.with_structured_output(OrderSummary).invoke("x")
    assert out.status == "lost"


# ---------------------------------------------------------------
# create_agent
# ---------------------------------------------------------------


def test_create_agent_runs_tools_and_answers():
    model = scripted(call("get_order", order_id="LL-10423"),
                     "Order LL-10423 was delivered.")
    agent = create_agent(model, [get_order])
    out = agent.invoke({"messages": [("user", "Status?")]})
    kinds = [m.type for m in out["messages"]]
    assert kinds == ["human", "ai", "tool", "ai"]
    tool_msg = out["messages"][2]
    assert tool_msg.tool_call_id == out["messages"][1].tool_calls[
        0]["id"]
    assert "delivered" in tool_msg.content
    answer = out["messages"][-1].content
    assert answer.startswith("Order LL-10423")
    assert model.calls == 2


def test_create_agent_tool_strategy():
    model = scripted(call("get_order", order_id="LL-10423"),
                     {"order_id": "LL-10423",
                      "status": "delivered"})
    agent = create_agent(
        model, [get_order],
        response_format=ToolStrategy(OrderSummary))
    out = agent.invoke({"messages": [("user", "Status?")]})
    assert out["structured_response"] == OrderSummary(
        order_id="LL-10423", status="delivered")
    turn = model.last_turn
    assert turn.tool_choice == "any"
    assert "OrderSummary" in turn.tool_names
    assert turn.response_format is None


def test_create_agent_provider_strategy_and_auto():
    for fmt in (ProviderStrategy(OrderSummary), OrderSummary):
        model = scripted(call("get_order", order_id="LL-1"),
                         {"order_id": "LL-1", "status": "paid"})
        agent = create_agent(model, [get_order],
                             response_format=fmt)
        out = agent.invoke({"messages": [("user", "Status?")]})
        assert out["structured_response"].status == "paid"
        turn = model.last_turn
        assert turn.response_format["properties"]["order_id"]
        assert turn.response_name == "OrderSummary"
        assert "OrderSummary" not in turn.tool_names


@pytest.mark.parametrize("fmt, kind", [
    (ToolStrategy(Ticket), "tool"),
    (ProviderStrategy(Ticket), "provider"),
    (ToolStrategy(TICKET_SCHEMA), "tool"),
    (ProviderStrategy(TICKET_SCHEMA), "provider"),
])
def test_create_agent_typeddict_and_json_schema(fmt, kind):
    data = ({"subject": "Late", "priority": "high"}
            if "Ticket" in repr(fmt.schema)
            else {"score": 0.9, "reason": "fine"})
    model = scripted(data)
    agent = create_agent(model, [get_order], response_format=fmt)
    out = agent.invoke({"messages": [("user", "x")]})
    assert out["structured_response"] == data
    turn = model.last_turn
    assert (turn.response_format is None) == (kind == "tool")


def test_create_agent_with_summarization_middleware():
    steps = [f"Answer number {i} about order LL-1000{i}."
             for i in range(6)]
    model = scripted(*steps)
    summary = SummarizationMiddleware(
        model=summarizer_model(), trigger=("tokens", 60),
        keep=("messages", 2))
    agent = create_agent(model, [], middleware=[summary],
                         checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "s"}}
    for i in range(6):
        text = f"Question {i} about LL-1000{i}"
        out = agent.invoke({"messages": [("user", text)]}, cfg)
    texts = [m.content for m in out["messages"]]
    assert any("summary" in t.lower() for t in texts)
    assert any("Key facts:" in t for t in texts)
    assert len(out["messages"]) < 12


def test_summarization_fraction_trigger_uses_the_profile():
    small = summarizer_model(context_window=400)
    mw = SummarizationMiddleware(model=small,
                                 trigger=("fraction", 0.5))
    assert mw._get_profile_limits() == 400
    assert small.profile["tool_calling"] is True
    assert small.profile["structured_output"] is True
    assert small.profile["image_inputs"] is False
    assert small.profile["reasoning_output"] is False


def test_create_agent_with_human_in_the_loop():
    model = scripted(
        call("refund_order", order_id="LL-10423", amount=54.0,
             reason="defective"),
        "Refunded.",
        call("refund_order", order_id="LL-10877", amount=320.0,
             reason="wrong size"),
        "I did not refund it.")
    agent = create_agent(
        model, [refund_order], checkpointer=InMemorySaver(),
        middleware=[HumanInTheLoopMiddleware(
            interrupt_on={"refund_order": True})])
    cfg = {"configurable": {"thread_id": "h1"}}
    first = agent.invoke({"messages": [("user", "refund")]}, cfg,
                         version="v2")
    assert first.interrupts
    request = first.interrupts[0].value["action_requests"][0]
    assert request["args"]["amount"] == 54.0
    done = agent.invoke(Command(resume={"decisions": [
        {"type": "approve"}]}), cfg, version="v2")
    assert done.value["messages"][-1].content == "Refunded."
    cfg2 = {"configurable": {"thread_id": "h2"}}
    agent.invoke({"messages": [("user", "refund")]}, cfg2)
    out = agent.invoke(Command(resume={"decisions": [
        {"type": "reject", "message": "Too much."}]}), cfg2)
    tool_msg = [m for m in out["messages"] if m.type == "tool"][0]
    assert tool_msg.status == "error"
    assert out["messages"][-1].content == "I did not refund it."


def test_model_retry_and_fallback_middleware():
    flaky = scripted("Recovered.", fail_on=[1])
    agent = create_agent(flaky, [], middleware=[
        ModelRetryMiddleware(max_retries=2, initial_delay=0,
                             jitter=False)])
    out = agent.invoke({"messages": [("user", "hi")]})
    assert out["messages"][-1].content == "Recovered."
    assert flaky.calls == 2
    broken = scripted("never", fail_on=range(1, 10))
    backup = scripted("From the backup.")
    agent = create_agent(broken, [], middleware=[
        ModelFallbackMiddleware(backup)])
    out = agent.invoke({"messages": [("user", "hi")]})
    assert out["messages"][-1].content == "From the backup."


# ---------------------------------------------------------------
# LangGraph: StateGraph, ToolNode, stream modes
# ---------------------------------------------------------------


def build_graph(model):
    bound = model.bind_tools([get_order])

    def agent(state: MessagesState):
        return {"messages": [bound.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([get_order]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


def test_state_graph_with_tool_node():
    model = scripted(call("get_order", order_id="LL-10423"),
                     "It was delivered.")
    graph = build_graph(model)
    out = graph.invoke({"messages": [("user", "Status?")]})
    assert [m.type for m in out["messages"]] == [
        "human", "ai", "tool", "ai"]


def test_stream_mode_messages_version_v2():
    model = scripted(call("get_order", order_id="LL-10423"),
                     "Order LL-10423 was delivered on time.")
    graph = build_graph(model)
    parts = list(graph.stream(
        {"messages": [("user", "Status?")]},
        stream_mode="messages", version="v2"))
    assert all(p["type"] == "messages" for p in parts)
    chunks = [p["data"][0] for p in parts
              if p["data"][1]["langgraph_node"] == "agent"]
    text = "".join(c.text for c in chunks)
    assert text == "Order LL-10423 was delivered on time."
    assert sum(1 for c in chunks if c.text) >= 6
    assert any(c.tool_call_chunks for c in chunks)
    tools = [p["data"][0] for p in parts
             if isinstance(p["data"][0], ToolMessage)]
    assert tools and "delivered" in tools[0].content


def test_create_agent_streams_updates_v2():
    model = scripted(call("get_order", order_id="LL-1"), "Done.")
    agent = create_agent(model, [get_order])
    parts = list(agent.stream(
        {"messages": [("user", "x")]},
        stream_mode="updates", version="v2"))
    nodes = [next(iter(p["data"])) for p in parts]
    assert nodes == ["model", "tools", "model"]


# ---------------------------------------------------------------
# reliability: errors, retries, fallbacks, limits, cache
# ---------------------------------------------------------------


def test_context_overflow_error():
    model = scripted("x", context_window=20)
    with pytest.raises(ContextOverflowError, match="20"):
        model.invoke("word " * 40)


def test_injected_rate_limit_faults_and_custom_faults():
    model = scripted("ok", loop=True, fail_on=[2])
    model.invoke("a")
    with pytest.raises(ModelRateLimitError) as err:
        model.invoke("b")
    assert err.value.is_retryable
    assert "call 2" in str(err.value)
    model.invoke("c")
    other = scripted("ok", fail_on=[1], fail_with=TimeoutError)
    with pytest.raises(TimeoutError):
        other.invoke("a")
    boom = RuntimeError("boom")
    third = scripted("ok", fail_on=[1], fail_with=boom)
    with pytest.raises(RuntimeError, match="boom"):
        third.invoke("a")


def test_with_retry_recovers_from_injected_faults():
    model = scripted("Done.", fail_on=[1, 2])
    retrying = model.with_retry(stop_after_attempt=3,
                                wait_exponential_jitter=False)
    assert retrying.invoke("go").content == "Done."
    assert model.calls == 3


def test_with_fallbacks_switches_model():
    primary = scripted("never", fail_on=[1])
    backup = scripted("From the backup.")
    chain = primary.with_fallbacks([backup])
    assert chain.invoke("go").content == "From the backup."


def test_rate_limiter_is_honored():
    limiter = InMemoryRateLimiter(requests_per_second=200,
                                  check_every_n_seconds=0.001,
                                  max_bucket_size=1)
    model = echo(rate_limiter=limiter)
    out = model.batch(["a", "b", "c"])
    assert len(out) == 3
    assert limiter.available_tokens < 1


def test_global_and_per_model_cache():
    set_llm_cache(InMemoryCache())
    model = scripted("first", "second")
    a = model.invoke("same question")
    t = clock.elapsed()
    b = model.invoke("same question")
    assert b.content == a.content == "first"
    assert model.calls == 1
    assert clock.elapsed() == t
    assert b.usage_metadata.get("total_cost") == 0
    set_llm_cache(None)
    own = scripted("x", "y", cache=InMemoryCache())
    assert own.invoke("q").content == own.invoke("q").content
    assert own.calls == 1


def test_usage_metadata_callback_handler():
    model = scripted("one", "two words")
    with get_usage_metadata_callback() as cb:
        a = model.invoke("hi")
        b = model.invoke("hello")
    usage = cb.usage_metadata["larch-sim-1"]
    assert usage["input_tokens"] == (
        a.usage_metadata["input_tokens"]
        + b.usage_metadata["input_tokens"])
    assert usage["total_tokens"] == (
        a.usage_metadata["total_tokens"]
        + b.usage_metadata["total_tokens"])


def test_token_counting_api_and_trim_messages():
    model = scripted("x")
    msgs = [SystemMessage("Be brief."), HumanMessage("one two"),
            AIMessage("three"), HumanMessage("four five six")]
    assert model.get_num_tokens("conversation") == 3
    assert model.get_num_tokens_from_messages(msgs) == \
        tokens.count_messages(msgs)
    assert len(model.get_token_ids("hello world")) == 2
    kept = trim_messages(msgs, max_tokens=16, token_counter=model,
                         strategy="last", include_system=True)
    assert kept[0].type == "system"
    assert kept[-1].content == "four five six"
    assert len(kept) < len(msgs)


def test_stop_sequences_and_max_tokens():
    model = scripted("Yes. END of answer.", "a b c d e f g h",
                     max_tokens=None)
    assert model.invoke("x", stop=["END"]).content == "Yes. "
    short = scripted("a b c d e f g h", max_tokens=3)
    msg = short.invoke("x")
    assert msg.content == "a b c"
    assert msg.response_metadata["finish_reason"] == "length"


# ---------------------------------------------------------------
# scripted, think, echo, get_model
# ---------------------------------------------------------------


def test_script_exhausted_and_loop_and_reset():
    model = scripted("only")
    model.invoke("a")
    with pytest.raises(ScriptExhausted, match="loop=True"):
        model.invoke("b")
    larch.reset()
    assert model.calls == 0
    assert model.invoke("again").content == "only"
    looping = scripted("a", "b", loop=True)
    got = [looping.invoke(str(i)).content for i in range(5)]
    assert got == ["a", "b", "a", "b", "a"]


def test_function_steps_see_the_turn():
    def step(turn):
        return say(f"You wrote {turn.last_human!r}.")

    model = scripted(step)
    assert model.invoke("hello").content == "You wrote 'hello'."


def test_think_gives_a_reasoning_block():
    model = scripted(think("Check the order first.",
                           call("get_order", order_id="LL-1")),
                     think("It is delivered.", "Delivered."))
    first = model.bind_tools([get_order]).invoke("status?")
    kinds = [b["type"] for b in first.content_blocks]
    assert kinds[0] == "reasoning"
    assert first.tool_calls[0]["name"] == "get_order"
    second = model.invoke("status?")
    assert second.text == "Delivered."
    details = second.usage_metadata["output_token_details"]
    assert details["reasoning"] == tokens.count(
        "It is delivered.")
    streamed = scripted(think("a b", "c d")).stream("x")
    merged = merge(list(streamed))
    assert merged.text == "c d"


def test_get_model_selects_by_name_and_environment(monkeypatch):
    assert get_model().model_name == "larch-sim-1"
    monkeypatch.setenv("LARCH_MODEL", "sim-weak")
    assert get_model().model_name == "larch-sim-1-mini"
    assert get_model("sim-strong").model_name == "larch-sim-1-pro"
    ollama = get_model("ollama:qwen3:4b")
    assert type(ollama).__name__ == "ChatOllama"
    assert ollama.model == "qwen3:4b"
    with pytest.raises(ImportError, match="langchain-groq"):
        get_model("groq:some-model")


def test_unknown_constructor_argument_is_rejected():
    with pytest.raises(ValueError):
        PolicyChatModel(policy=lambda t: "x", polcy=1)
    model = PolicyChatModel(policy=lambda t: "x", temperature=0)
    assert model.invoke("x").content == "x"


def test_policy_must_return_a_message_like_value():
    model = PolicyChatModel(policy=lambda t: 42)
    with pytest.raises(TypeError, match="a policy returned int"):
        model.invoke("x")


def test_default_simulator_is_steady_until_it_gets_a_seed():
    from larch import wire
    from larch.models import get_model
    from langchain_openai import ChatOpenAI
    steady, seeded = get_model(), get_model(seed=0)
    assert steady.policy.knobs.p_hallucinate == 0
    assert steady.policy.knobs.p_search == 1
    assert seeded.policy.knobs.p_hallucinate > 0
    assert get_model("sim-weak").policy.knobs.p_omit > 0
    assert get_model(p_omit=1.0).policy.knobs.p_omit == 1
    with wire.serve() as srv:
        kw = dict(model="larch-sim-1", base_url=srv.base_url,
                  api_key="larch")
        ask = "Where is my order LL-12006?"
        assert ChatOpenAI(**kw).invoke(ask).text == \
            steady.invoke(ask).text
        assert ChatOpenAI(seed=0, **kw).invoke(ask).text == \
            seeded.invoke(ask).text
        assert srv._brain(0).policy.knobs.p_hallucinate > 0
        assert srv._brain(None).policy.knobs.p_hallucinate == 0


def test_real_model_gets_a_seed_only_if_its_class_takes_one(monkeypatch):
    from larch.models import get_model
    monkeypatch.setenv("LARCH_MODEL", "anthropic:claude-opus-5-5")
    claude = get_model(seed=0, api_key="placeholder")
    assert type(claude).__name__ == "ChatAnthropic"
    assert "seed" not in claude.model_kwargs
    assert "seed" not in claude._get_request_payload("hi")
    monkeypatch.setenv("LARCH_MODEL", "openai:gpt-6-luna")
    luna = get_model(seed=7, api_key="placeholder")
    assert luna.seed == 7
    assert get_model("sim", seed=0).policy.knobs.p_hallucinate > 0
