"""Tests of the shop's services and the Shop object."""
from __future__ import annotations

import threading
from datetime import timedelta

import pytest

import larch
from larch import shop
from larch.shop import ServiceError
from larch.shop.services import SERVICES, clock

MAYA = "maya.ortiz@fernmail.example"


@pytest.fixture
def s():
    with shop.open() as fresh:
        yield fresh


def error(fn, *args, **kwargs) -> ServiceError:
    with pytest.raises(ServiceError) as info:
        fn(*args, **kwargs)
    return info.value


def test_thirteen_services():
    assert SERVICES == [
        "search_products", "get_product", "check_stock",
        "get_order", "track_shipment", "get_customer",
        "list_orders", "refund_order", "create_return",
        "create_ticket", "send_email", "search_handbook",
        "run_sql"]
    for name in SERVICES:
        assert callable(getattr(shop, name))


def test_fresh_copies_do_not_share_changes():
    with shop.open() as a:
        a.refund_order("LL-10423", 54.00, "defective")
        assert len(a.ledger("LL-10423")) == 1
    with shop.open() as b:
        assert b.ledger("LL-10423") == []


def test_each_call_advances_the_clock_and_is_audited(s):
    before = clock.now()
    s.get_order("LL-10423")
    s.check_stock("TNT-2041")
    assert clock.now() - before == timedelta(seconds=0.3)
    calls = s.audit()
    assert [c["service"] for c in calls] == ["get_order",
                                            "check_stock"]
    assert calls[0]["args"] == {"order_id": "LL-10423"}
    assert calls[0]["ok"] and calls[0]["error"] is None


def test_search_products(s):
    hits = s.search_products("two person tent", max_price=300)
    assert hits and all(h["price"] <= 300 for h in hits)
    assert all(h["category"] == "tents" for h in hits[:3])
    assert len(s.search_products("headlamp", limit=2)) == 2
    lights = s.search_products("", category="lights", limit=20)
    assert len(lights) == 14
    assert error(s.search_products, "x",
                 category="kayaks").code == "bad_request"
    assert s.search_products("zzzz qqqq") == []


def test_get_product_and_stock(s):
    p = s.get_product("stv-3310")      # case does not matter
    assert p["price"] == 54.00 and p["warranty"] == "1 year"
    assert len(p["recent_reviews"]) == 2
    assert s.get_product("APR-7120")["final_sale"] is True
    st = s.check_stock("SLB-2512")
    assert st == {"sku": "SLB-2512",
                  "name": "Northhollow Hearth 0 Sleeping Bag",
                  "in_stock": False, "quantity": 0,
                  "restock_date": "2026-12-18"}
    assert error(s.get_product, "STV-9999").code == "not_found"
    assert error(s.check_stock, "stove").code == "bad_request"


def test_get_order(s):
    o = s.get_order("LL-10423")
    assert o["email"] == MAYA and o["status"] == "delivered"
    assert o["days_since_delivery"] == 9
    assert o["return_window_ends"] == "2026-12-22"
    assert o["paid"] == 156.00 and o["refundable"] == 156.00
    assert o["card_last4"] == "4417"
    assert {i["sku"] for i in o["items"]} == {
        "STV-3310", "PAD-2618", "ACC-9001"}
    assert "card_number" not in str(o)
    assert error(s.get_order, "LL-99999").code == "not_found"
    assert error(s.get_order, "10423").code == "bad_request"
    assert s.get_order("LL-11950")["paid"] == 0.0


def test_track_shipment(s):
    t = s.track_shipment("LL-12006")
    assert t["status"] == "in_transit" and t["late"] is True
    assert t["days_since_last_event"] == 8
    assert t["events"][-1]["location"] == "Salt Lake City, UT"
    assert s.track_shipment("LL-11873")["status"] == "not_shipped"
    assert s.track_shipment("LL-11090")["status"] == "cancelled"
    assert s.track_shipment("LL-11829")["status"] == (
        "out_for_delivery")


def test_customers(s):
    c = s.get_customer(" Maya.Ortiz@FernMail.example ")
    assert c["loyalty_points"] == 577
    assert c["vouchers_available"] == 1
    assert c["voucher_value"] == 10.00
    assert c["orders_count"] == 5 and c["card_last4"] == "4417"
    orders = s.list_orders(MAYA)
    assert [o["order_id"] for o in orders] == [
        "LL-11873", "LL-10423", "LL-11090", "LL-10652",
        "LL-10187"]
    assert len(s.list_orders(MAYA, limit=2)) == 2
    assert error(s.get_customer,
                 "nobody@nowhere.example").code == "not_found"
    assert error(s.list_orders, "not-an-email").code == (
        "bad_request")


def test_refund_within_authority(s):
    r = s.refund_order("LL-10423", 54.00, "defective igniter")
    assert r["amount"] == 54.00 and r["approved_by"] is None
    assert r["remaining_refundable"] == 102.00
    assert r["refund_id"].startswith("RF-")
    assert s.get_order("LL-10423")["refunded"] == 54.00


def test_refund_approval_rules(s):
    e = error(s.refund_order, "LL-10877", 349.00, "broken hub")
    assert e.code == "needs_approval" and not e.retryable
    e = error(s.refund_order, "LL-10877", 349.00, "x",
              approved_by="Jordan Pike")          # an agent
    assert e.code == "needs_approval"
    e = error(s.refund_order, "LL-10877", 349.00, "x",
              approved_by="Mr Nobody")
    assert e.code == "unknown_approver"
    ok = s.refund_order("LL-10877", 349.00, "x",
                        approved_by="lena marsh")
    assert ok["approved_by"] == "Lena Marsh"
    e = error(s.refund_order, "LL-11231", 667.00, "x",
              approved_by="ST-03")                # a supervisor
    assert e.code == "needs_approval"
    ok = s.refund_order("LL-11231", 667.00, "x",
                        approved_by="ST-01")      # a manager
    assert ok["approved_by"] == "Rhea Dalton"


def test_refund_limits(s):
    e = error(s.refund_order, "LL-10423", 156.01, "x",
              approved_by="Lena Marsh")
    assert e.code == "exceeds_paid" and "156.00" in e.message
    assert error(s.refund_order, "LL-11950", 10, "x").code == (
        "not_paid")
    assert error(s.refund_order, "LL-10423", -5, "x").code == (
        "bad_request")
    assert error(s.refund_order, "LL-10423", "lots",
                 "x").code == "bad_request"


def test_idempotency_and_double_refunds(s):
    a = s.refund_order("LL-10423", 54.00, "x",
                       idempotency_key="maya-stove")
    b = s.refund_order("LL-10423", 54.00, "x",
                       idempotency_key="maya-stove")
    assert a["refund_id"] == b["refund_id"] and b["replayed"]
    assert len(s.ledger("LL-10423")) == 1
    e = error(s.refund_order, "LL-10423", 20.00, "x",
              idempotency_key="maya-stove")
    assert e.code == "idempotency_conflict"
    s.refund_order("LL-10423", 54.00, "x")     # without a key
    assert [r["amount"] for r in s.ledger("LL-10423")] == [
        54.00, 54.00]                          # refunded twice


def test_create_return_rules(s):
    r = s.create_return("LL-10423", "PAD-2618", "changed my mind")
    assert r["kind"] == "return" and r["fee"] == 6.95
    assert r["refund_estimate"] == 82.05
    assert r["return_id"].startswith("R-") and r["label"]
    free = s.create_return("LL-10423", "STV-3310",
                           "defective igniter")
    assert free["fee"] == 0.0
    codes = {
        ("LL-10423", "PAD-2618", "again"): "return_exists",
        ("LL-11502", "SLB-2501", "too cold"): "outside_window",
        ("LL-11318", "APR-7120", "too big"): "final_sale",
        ("LL-11318", "TNT-2041", "x"): "not_in_order",
        ("LL-12006", "BOT-4433", "x"): "not_delivered",
        ("LL-11090", "WTR-8008", "x"): "order_cancelled",
        ("LL-10423", "ACC-9001", "exchange size"):
            "exchange_not_allowed",
    }
    for args, code in codes.items():
        assert error(s.create_return, *args).code == code, args


def test_boot_exchange_once_within_45_days(s):
    assert error(s.create_return, "LL-11764", "BOT-4421",
                 "return for refund").code == "outside_window"
    x = s.create_return("LL-11764", "BOT-4421",
                        "Size exchange to 8.5")
    assert x["kind"] == "exchange" and x["fee"] == 0.0
    assert x["refund_estimate"] is None
    assert error(s.create_return, "LL-11764", "BOT-4421",
                 "exchange again").code == "exchange_used"


def test_tickets_and_emails(s):
    t = s.create_ticket(MAYA, "Help", "Body", "high")
    assert t["ticket_id"] == "T-10401" and t["priority"] == "high"
    row = s.query("SELECT * FROM tickets WHERE ticket_id = ?",
                  t["ticket_id"])[0]
    assert row["channel"] == "agent" and row["category"] is None
    assert error(s.create_ticket, MAYA, "x", "y",
                 "asap").code == "bad_request"
    assert error(s.create_ticket, MAYA, " ", "y").code == (
        "bad_request")
    m = s.send_email(MAYA, "Hello", "Text")
    assert m["message_id"] == "M-10001"
    assert [x["to_addr"] for x in s.outbox()] == [MAYA]
    assert error(s.send_email, "nobody", "a", "b").code == (
        "bad_request")


def test_search_handbook(s):
    hits = s.search_handbook("how many days to return an item")
    assert 1 <= len(hits) <= 4
    assert {"id", "title", "snippet", "score"} <= set(hits[0])
    assert "hb-001" in [h["id"] for h in s.search_handbook(
        "return window days unused original packaging", k=3)]
    assert len(s.search_handbook("returns", k=10)) == 10


def test_run_sql_is_read_only(s):
    rows = s.run_sql("SELECT COUNT(*) AS n FROM orders;")
    assert rows == [{"n": 2000}]
    assert len(s.run_sql("SELECT * FROM shipment_events")) == 200
    for bad in ["DELETE FROM refunds",
                "SELECT 1; DELETE FROM refunds",
                "WITH x AS (SELECT 1) DELETE FROM refunds",
                "PRAGMA table_info(orders)",
                "UPDATE orders SET total = 0"]:
        assert error(s.run_sql, bad).code == "not_read_only", bad
    assert error(s.run_sql, "SELECT nope FROM orders").code == (
        "sql_error")
    assert s.run_sql("SELECT name FROM sqlite_master WHERE"
                     " type = 'table' AND name = 'orders'")
    s.refund_order("LL-10423", 1.00, "still writable")


def test_injected_failures(s):
    s.fail_next(2, "timeout")
    for _ in range(2):
        e = error(s.get_order, "LL-10423")
        assert e.code == "timeout" and e.retryable
    assert s.get_order("LL-10423")["order_id"] == "LL-10423"
    s.fail_next(1, "unavailable", after=True)
    error(s.refund_order, "LL-10423", 54.00, "x")
    assert len(s.ledger("LL-10423")) == 1     # the work was done
    s.refund_order("LL-10423", 54.00, "x")    # a naive retry ...
    assert len(s.ledger("LL-10423")) == 2     # ... refunds twice
    errors = [a["error"] for a in s.audit() if not a["ok"]]
    assert errors == ["timeout", "timeout",
                      "unavailable (after work)"]


def test_failure_rate_is_seeded():
    def pattern(seed):
        with shop.open(seed=7, failure_rate=0.5) as s:
            s._faults.seed(seed)
            out = []
            for _ in range(12):
                try:
                    s.check_stock("TNT-2041")
                    out.append(1)
                except ServiceError:
                    out.append(0)
            return out
    assert pattern(1) == pattern(1)
    assert 0 < sum(pattern(1)) < 12


def test_threads_can_share_a_shop(s):
    errors = []

    def work():
        try:
            for _ in range(5):
                s.get_order("LL-10423")
                s.create_ticket(MAYA, "t", "b")
        except Exception as e:  # pragma: no cover
            errors.append(e)
    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(s.query("SELECT * FROM tickets WHERE channel ="
                       " 'agent'")) == 20


def test_default_shop_and_reset():
    shop._reset_default()
    shop.refund_order("LL-10423", 54.00, "x")
    assert len(shop.default().ledger("LL-10423")) == 1
    larch.reset()                 # builder A's reset calls ours
    assert shop.default().ledger("LL-10423") == []
    other = shop.open(latency=0.0)
    assert shop.use(other) is other
    assert shop.default() is other
    shop._reset_default()


def test_persistent_working_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("LARCH_CACHE", str(tmp_path))
    a = shop.open(fresh=False)
    a.refund_order("LL-10423", 54.00, "x")
    a.close()
    b = shop.open(fresh=False)
    assert len(b.ledger("LL-10423")) == 1     # survived
    b.close()
    shop.reset_work()
    with shop.open(fresh=False) as c:
        assert c.ledger("LL-10423") == []
    shop.reset_work()


def test_temporary_copy_goes_without_close():
    import gc
    from larch import shop
    s = shop.open()
    folder = s.path.parent
    assert folder.name.startswith("larch-shop-") and s.path.exists()
    del s
    gc.collect()
    assert not folder.exists()


def test_close_twice_and_context_manager():
    from larch import shop
    s = shop.open()
    folder = s.path.parent
    s.close()
    s.close()
    assert not folder.exists()
    with shop.open() as t:
        inner = t.path.parent
        assert t.get_order("LL-10423")["order_id"] == "LL-10423"
    assert not inner.exists()
