"""The promises of the analyst, each as a test."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

import sqlite3

import pytest

from ch65.analyst import checks
from ch65.analyst.agent import SORRY, build
from ch65.analyst.data import open_data, select
from ch65.quarter import ASK, FAN_OUT, PARTS, WHOLE, lead
from larch import shop
from larch.models import scripted


@pytest.fixture
def con():
    return open_data(shop.open())


def test_the_door_only_reads(con):
    for sql in ("DELETE FROM orders", "ATTACH DATABASE 'x' AS x",
                "UPDATE orders SET total = 0"):
        with pytest.raises(sqlite3.DatabaseError):
            select(con, sql)
    rows, _ = select(con, "SELECT card_last4 FROM orders LIMIT 1")
    assert rows == [{"card_last4": None}]


def test_a_fan_out_does_not_add_up(con):
    whole = select(con, WHOLE)[0]
    assert checks.adds_up(select(con, PARTS)[0], whole) == []
    assert checks.adds_up(select(con, FAN_OUT)[0], whole)


def test_a_lost_limit_is_seen(con):
    rows, more = select(con, "SELECT name, price FROM products"
                             " ORDER BY price DESC")
    found = checks.form("Which three products cost the most?",
                        rows, more)
    assert found == ["3 asked for, 150 came back"]


def test_no_number_without_a_result(con, tmp_path):
    agent = build(lead(slips=False), con, folder=tmp_path)
    out = agent.invoke({"messages": [("human", ASK)]})
    assert "USD 32,149.00" in out["messages"][-1].text
    liar = build(scripted("It was 41,000.", loop=True), con)
    out = liar.invoke({"messages": [("human", ASK)]})
    assert out["messages"][-1].text.startswith(SORRY)
