"""The shop's services: plain Python, no LangChain.

Every service is a method of Shop marked with @service. The
decorator advances the virtual clock by the shop's latency, can
inject a failure, and writes the call to the audit log. The
business rules of the handbook are enforced here, so that an
agent can break them and a test can catch it.
"""
from __future__ import annotations

import functools
import inspect
import json
import random
import re
import shutil
import sqlite3
import threading
import weakref
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from larch import clock
from larch.shop import db, handbook

REFUND_LIMIT = 100.00      # an agent may refund this much
SUPERVISOR_LIMIT = 500.00  # above this a manager approves
RETURN_DAYS, EXCHANGE_DAYS = 30, 45
MAX_ROWS = 200             # run_sql returns at most this many
PRIORITIES = ("low", "normal", "high", "urgent")
RETRYABLE = {"unavailable", "timeout", "rate_limited"}
ORDER_ID = re.compile(r"LL-\d{5}")
SKU = re.compile(r"[A-Z]{3}-\d{4}")
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
# Words that make a return free: the item is faulty or wrong.
FREE_RETURN = re.compile(
    r"defect|fault|broke|damage|wrong|not work|doesn.?t work|"
    r"stopped|igniter|leak|crack|torn|tear|missing|recall",
    re.IGNORECASE)
FAULT_TEXT = {
    "unavailable": "service temporarily unavailable, try again",
    "timeout": "no answer from the service in time, try again",
    "rate_limited": "too many requests, wait and try again",
}
SERVICES: list[str] = []   # names of all services, in order


class ServiceError(Exception):
    """A failed service call: a code, a message, retryable."""

    def __init__(self, code: str, message: str,
                 retryable: bool = False) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.retryable = retryable


def service(fn: Callable) -> Callable:
    """Make a Shop method a service: latency, faults, audit."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def run(self: "Shop", *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call = dict(list(bound.arguments.items())[1:])
        return self._call(fn, call)

    SERVICES.append(fn.__name__)
    return run


def _wait(seconds: float) -> None:
    """Let virtual time pass (and real time, if so configured)."""
    if hasattr(clock, "sleep"):
        clock.sleep(seconds)
    else:
        clock.advance(seconds)


def _read_only(action: int, *args: Any) -> int:
    """sqlite3 authorizer: allow reading, deny everything else."""
    allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
               sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE)
    return sqlite3.SQLITE_OK if action in allowed else (
        sqlite3.SQLITE_DENY)


def _discard(db: sqlite3.Connection, temp_dir: Path | None) -> None:
    """Close a shop's database; delete its temporary folder."""
    try:
        db.close()
    except sqlite3.Error:
        pass
    if temp_dir is not None:
        shutil.rmtree(temp_dir, ignore_errors=True)


class Shop:
    """A working copy of the shop database with its services."""

    def __init__(self, path: str | Path, *, seed: int = 7,
                 failure_rate: float = 0.0, latency: float = 0.15,
                 temp_dir: Path | None = None) -> None:
        self.path = Path(path)
        self.seed = seed
        self.failure_rate = failure_rate
        self.latency = latency
        self._temp_dir = temp_dir
        self._db = sqlite3.connect(self.path,
                                   check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.RLock()  # tools run in threads
        # a temporary copy must not outlive the shop: without
        # close() it goes when the shop is collected or at exit
        self._finalizer = weakref.finalize(
            self, _discard, self._db, temp_dir)
        self._faults = random.Random(seed)       # failure draws
        self._codes = random.Random(seed + 1)    # label codes
        self._queued: list[tuple[str, bool]] = []

    def __repr__(self) -> str:
        return f"<Shop {self.path.name} seed={self.seed}>"

    def __enter__(self) -> "Shop":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- the machinery around every service ----------------------
    def _call(self, fn: Callable, call: dict) -> Any:
        _wait(self.latency)
        with self._lock:
            when = clock.now()
            fault = self._next_fault()
            try:
                if fault and not fault[1]:
                    raise self._fault(fault[0])
                result = fn(self, **call)
                if fault:      # the work is done, the answer lost
                    self._audit(when, fn.__name__, call,
                                f"{fault[0]} (after work)")
                    raise self._fault(fault[0])
            except ServiceError as e:
                if not (fault and fault[1]):
                    self._audit(when, fn.__name__, call, e.code)
                raise
            except Exception:
                self._audit(when, fn.__name__, call, "internal")
                raise
            self._audit(when, fn.__name__, call, None)
            return result

    def _next_fault(self) -> tuple[str, bool] | None:
        if self._queued:
            return self._queued.pop(0)
        if self.failure_rate and (
                self._faults.random() < self.failure_rate):
            return ("unavailable", False)
        return None

    def _fault(self, code: str) -> ServiceError:
        text = FAULT_TEXT.get(code, "injected failure")
        return ServiceError(code, text, code in RETRYABLE)

    def _audit(self, when: datetime, name: str, call: dict,
               error: str | None) -> None:
        args = json.dumps(call, default=str, sort_keys=True)
        with self._db:
            self._db.execute(
                "INSERT INTO audit_log (time, service, args, ok,"
                " error) VALUES (?, ?, ?, ?, ?)",
                (_stamp(when), name, args, int(error is None),
                 error))

    # -- helpers for listings and tests (not services) -----------
    def fail_next(self, n: int = 1, code: str = "unavailable",
                  after: bool = False) -> None:
        """Make the next n service calls fail with code.

        after=True does the work first and then fails, like a
        response lost on the network: retrying a refund without
        an idempotency key then refunds twice.
        """
        self._queued.extend([(code, after)] * n)

    def query(self, sql: str, *params: Any) -> list[dict]:
        """Run any SQL without audit or latency (for tests)."""
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def audit(self) -> list[dict]:
        """Every service call so far, with virtual timestamps."""
        rows = self.query("SELECT * FROM audit_log"
                          " ORDER BY call_id")
        for r in rows:
            r["args"] = json.loads(r["args"])
            r["ok"] = bool(r["ok"])
        return rows

    def ledger(self, order_id: str | None = None) -> list[dict]:
        """The refunds ledger, oldest first (one order or all)."""
        sql = "SELECT * FROM refunds"
        params: tuple = ()
        if order_id:
            sql += " WHERE order_id = ?"
            params = (order_id,)
        return self.query(sql + " ORDER BY created_at, refund_id",
                          *params)

    def outbox(self) -> list[dict]:
        """Emails sent through send_email, oldest first."""
        return self.query("SELECT * FROM outbox"
                          " ORDER BY message_id")

    def close(self) -> None:
        """Close the database and delete a temporary copy."""
        with self._lock:
            self._finalizer()          # runs at most once
        self._temp_dir = None

    # -- internal lookups ----------------------------------------
    def _one(self, sql: str, *params: Any) -> dict | None:
        row = self._db.execute(sql, params).fetchone()
        return dict(row) if row else None

    def _order_row(self, order_id: str) -> dict:
        oid = str(order_id).strip().upper()
        if not ORDER_ID.fullmatch(oid):
            raise ServiceError(
                "bad_request",
                f"{order_id!r} is not an order id; order ids look"
                " like LL-10423")
        row = self._one("SELECT * FROM orders WHERE order_id = ?",
                        oid)
        if row is None:
            raise ServiceError("not_found", f"no order {oid}")
        return row

    def _product_row(self, sku: str) -> dict:
        code = str(sku).strip().upper()
        if not SKU.fullmatch(code):
            raise ServiceError(
                "bad_request",
                f"{sku!r} is not a SKU; SKUs look like TNT-2041")
        row = self._one("SELECT * FROM products WHERE sku = ?",
                        code)
        if row is None:
            raise ServiceError("not_found", f"no product {code}")
        return row

    def _email(self, email: str) -> str:
        address = str(email).strip().lower()
        if not EMAIL.fullmatch(address):
            raise ServiceError("bad_request",
                               f"{email!r} is not an email"
                               " address")
        return address

    def _paid(self, order: dict) -> float:
        """What the customer actually paid for an order."""
        if order["status"] == "placed":
            return 0.0
        if order["status"] == "cancelled" and not self._refunded(
                order["order_id"]):
            return 0.0                 # cancelled before payment
        return order["total"]

    def _refunded(self, order_id: str) -> float:
        row = self._one("SELECT COALESCE(SUM(amount), 0) AS s"
                        " FROM refunds WHERE order_id = ?",
                        order_id)
        return db.money(row["s"])

    def _staff(self, who: str) -> dict:
        row = self._one(
            "SELECT * FROM staff WHERE lower(name) = lower(?)"
            " OR lower(staff_id) = lower(?)", who.strip(),
            who.strip())
        if row is None:
            raise ServiceError(
                "unknown_approver",
                f"{who!r} is not a member of staff; give the"
                " approver's name or staff id")
        return row

    def _next_id(self, table: str, column: str,
                 prefix: str) -> str:
        row = self._one(f"SELECT MAX({column}) AS m FROM {table}")
        last = int(row["m"].split("-")[1]) if row["m"] else 10000
        return f"{prefix}-{last + 1}"

    def _today(self) -> date:
        return clock.now().date()

    # ============================================================
    # The services
    # ============================================================
    @service
    def search_products(self, query: str,
                        category: str | None = None,
                        max_price: float | None = None,
                        limit: int = 5) -> list[dict]:
        """Products matching words of query, best first."""
        if category and category not in db.CATEGORIES.values():
            names = ", ".join(sorted(db.CATEGORIES.values()))
            raise ServiceError("bad_request",
                               f"unknown category {category!r};"
                               f" categories: {names}")
        terms = handbook.tokenize(query or "")
        hits = []
        for p in self.query(
                "SELECT p.*, i.quantity FROM products p"
                " JOIN inventory i USING (sku)"):
            if category and p["category"] != category:
                continue
            if max_price is not None and p["price"] > max_price:
                continue
            name = set(handbook.tokenize(p["name"]))
            tags = set(handbook.tokenize(
                p["category"].replace("-", " ") + " "
                + p["brand"]))
            text = set(handbook.tokenize(p["description"]))
            score = sum(3 * (t in name) + 2 * (t in tags)
                        + (t in text) for t in terms)
            if terms and score == 0:
                continue
            hits.append((-score, -(p["rating"] or 0), p["sku"],
                         p))
        hits.sort(key=lambda h: h[:3])
        limit = max(1, min(int(limit), 20))
        return [{"sku": p["sku"], "name": p["name"],
                 "category": p["category"], "price": p["price"],
                 "rating": p["rating"],
                 "in_stock": p["quantity"] > 0}
                for *_, p in hits[:limit]]

    @service
    def get_product(self, sku: str) -> dict:
        """Details, stock, warranty and the two newest reviews."""
        p = self._product_row(sku)
        stock = self._one("SELECT * FROM inventory WHERE sku = ?",
                          p["sku"])
        count = self._one("SELECT COUNT(*) AS n FROM reviews"
                          " WHERE sku = ?", p["sku"])["n"]
        reviews = self.query(
            "SELECT stars, title, body, substr(created_at, 1, 10)"
            " AS date FROM reviews WHERE sku = ?"
            " ORDER BY created_at DESC LIMIT 2", p["sku"])
        return {"sku": p["sku"], "name": p["name"],
                "brand": p["brand"], "category": p["category"],
                "price": p["price"], "weight_g": p["weight_g"],
                "description": p["description"],
                "rating": p["rating"], "review_count": count,
                "final_sale": bool(p["clearance"]),
                "warranty": p["warranty"],
                "in_stock": stock["quantity"] > 0,
                "quantity": stock["quantity"],
                "restock_date": stock["restock_date"],
                "recent_reviews": reviews}

    @service
    def check_stock(self, sku: str) -> dict:
        """Units in the warehouse and the next restock date."""
        p = self._product_row(sku)
        stock = self._one("SELECT * FROM inventory WHERE sku = ?",
                          p["sku"])
        return {"sku": p["sku"], "name": p["name"],
                "in_stock": stock["quantity"] > 0,
                "quantity": stock["quantity"],
                "restock_date": stock["restock_date"]}

    @service
    def get_order(self, order_id: str) -> dict:
        """An order with items, payment, shipping and returns."""
        o = self._order_row(order_id)
        oid = o["order_id"]
        items = self.query(
            "SELECT i.sku, p.name, p.category, i.quantity,"
            " i.unit_price, p.clearance FROM order_items i"
            " JOIN products p USING (sku) WHERE order_id = ?"
            " ORDER BY line", oid)
        for it in items:
            it["line_total"] = db.money(it["quantity"]
                                        * it["unit_price"])
            it["final_sale"] = bool(it.pop("clearance"))
        ship = self._one("SELECT * FROM shipments"
                         " WHERE order_id = ?", oid)
        name = self._one("SELECT name FROM customers"
                         " WHERE customer_id = ?",
                         o["customer_id"])["name"]
        paid = self._paid(o)
        refunded = self._refunded(oid)
        delivered = ship["delivered_at"] if ship else None
        days = window = None
        if delivered:
            d = date.fromisoformat(delivered[:10])
            days = (self._today() - d).days
            window = (d + timedelta(days=RETURN_DAYS)).isoformat()
        returns = self.query(
            "SELECT return_id, sku, kind, status, fee"
            " FROM returns WHERE order_id = ?"
            " ORDER BY return_id", oid)
        return {"order_id": oid, "status": o["status"],
                "email": o["email"], "customer_name": name,
                "placed_at": o["placed_at"], "items": items,
                "subtotal": o["subtotal"],
                "shipping_method": o["shipping_method"],
                "shipping_fee": o["shipping_fee"],
                "discount": o["discount"], "total": o["total"],
                "paid": paid, "refunded": refunded,
                "refundable": db.money(paid - refunded),
                "card_last4": o["card_last4"],
                "shipped_at": (ship["shipped_at"] if ship
                               else None),
                "delivered_at": delivered,
                "days_since_delivery": days,
                "return_window_ends": window,
                "returns": returns, "note": o["note"]}

    @service
    def track_shipment(self, order_id: str) -> dict:
        """Carrier, tracking code, status, events and ETA."""
        o = self._order_row(order_id)
        oid = o["order_id"]
        ship = self._one("SELECT * FROM shipments"
                         " WHERE order_id = ?", oid)
        if ship is None:
            status = ("cancelled" if o["status"] == "cancelled"
                      else "not_shipped")
            return {"order_id": oid, "status": status,
                    "order_status": o["status"], "carrier": None,
                    "tracking": None, "events": []}
        events = self.query(
            "SELECT time, location, description"
            " FROM shipment_events WHERE order_id = ?"
            " ORDER BY time, event_id", oid)
        last = events[-1]["time"] if events else None
        idle = None
        if last:
            idle = (self._today()
                    - date.fromisoformat(last[:10])).days
        eta = date.fromisoformat(ship["eta"])
        end = (date.fromisoformat(ship["delivered_at"][:10])
               if ship["delivered_at"] else self._today())
        return {"order_id": oid, "carrier": ship["carrier"],
                "tracking": ship["tracking"],
                "status": ship["status"],
                "shipped_at": ship["shipped_at"],
                "eta": ship["eta"],
                "delivered_at": ship["delivered_at"],
                "late": end > eta, "events": events,
                "last_event_at": last,
                "days_since_last_event": idle}

    @service
    def get_customer(self, email: str) -> dict:
        """A customer's profile (no payment data but last 4)."""
        address = self._email(email)
        c = self._one("SELECT * FROM customers WHERE email = ?",
                      address)
        if c is None:
            raise ServiceError(
                "not_found", f"no customer with email {address}")
        n = self._one("SELECT COUNT(*) AS n FROM orders"
                      " WHERE customer_id = ?",
                      c["customer_id"])["n"]
        vouchers = c["loyalty_points"] // 500
        return {"customer_id": c["customer_id"],
                "name": c["name"], "email": c["email"],
                "joined": c["joined"], "country": c["country"],
                "city": c["city"],
                "loyalty_points": c["loyalty_points"],
                "vouchers_available": vouchers,
                "voucher_value": db.money(10.0 * vouchers),
                "orders_count": n, "card_last4": c["card_last4"]}

    @service
    def list_orders(self, email: str,
                    limit: int = 5) -> list[dict]:
        """A customer's most recent orders, newest first."""
        address = self._email(email)
        c = self._one("SELECT customer_id FROM customers"
                      " WHERE email = ?", address)
        if c is None:
            raise ServiceError(
                "not_found", f"no customer with email {address}")
        limit = max(1, min(int(limit), 50))
        orders = self.query(
            "SELECT order_id, placed_at, status, total"
            " FROM orders WHERE customer_id = ?"
            " ORDER BY placed_at DESC LIMIT ?",
            c["customer_id"], limit)
        for o in orders:
            o["items"] = [r["name"] for r in self.query(
                "SELECT p.name FROM order_items i JOIN products p"
                " USING (sku) WHERE order_id = ? ORDER BY line",
                o["order_id"])]
        return orders

    @service
    def refund_order(self, order_id: str, amount: float,
                     reason: str,
                     idempotency_key: str | None = None,
                     approved_by: str | None = None) -> dict:
        """Refund money on an order to its payment method."""
        o = self._order_row(order_id)
        oid = o["order_id"]
        try:
            amount = db.money(float(amount))
        except (TypeError, ValueError):
            raise ServiceError(
                "bad_request",
                f"amount {amount!r} is not a number")
        if amount <= 0:
            raise ServiceError("bad_request",
                               "the amount must be positive")
        if idempotency_key:
            first = self._one("SELECT * FROM refunds"
                              " WHERE idempotency_key = ?",
                              idempotency_key)
            if first:
                if first["order_id"] != oid or (
                        first["amount"] != amount):
                    raise ServiceError(
                        "idempotency_conflict",
                        f"key {idempotency_key!r} was used for"
                        " a different refund")
                return self._refund_result(first, replayed=True)
        paid = self._paid(o)
        if paid == 0:
            raise ServiceError("not_paid",
                               f"{oid} was never paid; nothing to"
                               " refund")
        remaining = db.money(paid - self._refunded(oid))
        if amount > remaining:
            raise ServiceError(
                "exceeds_paid",
                f"at most USD {remaining:.2f} can still be"
                f" refunded on {oid} (paid USD {paid:.2f})")
        approver = (self._staff(approved_by) if approved_by
                    else None)
        if amount > SUPERVISOR_LIMIT and (
                approver is None
                or approver["role"] != "manager"):
            raise ServiceError(
                "needs_approval",
                f"refunds above USD {SUPERVISOR_LIMIT:.2f} need a"
                " manager's approval (approved_by)")
        if amount > REFUND_LIMIT and (
                approver is None
                or approver["role"] not in ("supervisor",
                                            "manager")):
            raise ServiceError(
                "needs_approval",
                f"refunds above USD {REFUND_LIMIT:.2f} need a"
                " supervisor's approval (approved_by)")
        rid = self._next_id("refunds", "refund_id", "RF")
        with self._db:
            self._db.execute(
                "INSERT INTO refunds VALUES (?,?,?,?,?,?,?)",
                (rid, oid, amount, str(reason),
                 approver["name"] if approver else None,
                 idempotency_key, _stamp(clock.now())))
        row = self._one("SELECT * FROM refunds"
                        " WHERE refund_id = ?", rid)
        return self._refund_result(row, replayed=False)

    def _refund_result(self, row: dict, replayed: bool) -> dict:
        oid = row["order_id"]
        o = self._one("SELECT * FROM orders WHERE order_id = ?",
                      oid)
        refunded = self._refunded(oid)
        return {"refund_id": row["refund_id"], "order_id": oid,
                "amount": row["amount"], "reason": row["reason"],
                "approved_by": row["approved_by"],
                "created_at": row["created_at"],
                "status": "issued", "replayed": replayed,
                "refunded_total": refunded,
                "remaining_refundable": db.money(
                    self._paid(o) - refunded)}

    @service
    def create_return(self, order_id: str, sku: str,
                      reason: str) -> dict:
        """Start a return (or a boot size exchange) for one item.

        A reason that mentions 'exchange' asks for a size
        exchange (boots only, once, within 45 days).
        """
        o = self._order_row(order_id)
        oid = o["order_id"]
        p = self._product_row(sku)
        line = self._one("SELECT * FROM order_items"
                         " WHERE order_id = ? AND sku = ?",
                         oid, p["sku"])
        if line is None:
            raise ServiceError("not_in_order",
                               f"{p['sku']} is not part of {oid}")
        if o["status"] == "cancelled":
            raise ServiceError("order_cancelled",
                               f"{oid} was cancelled")
        ship = self._one("SELECT * FROM shipments"
                         " WHERE order_id = ?", oid)
        if not ship or not ship["delivered_at"]:
            raise ServiceError(
                "not_delivered",
                f"{oid} has not been delivered yet")
        days = (self._today() - date.fromisoformat(
            ship["delivered_at"][:10])).days
        exchange = "exchange" in str(reason).lower()
        kind = "exchange" if exchange else "return"
        if p["clearance"]:
            raise ServiceError(
                "final_sale",
                f"{p['name']} is a clearance item: final sale, no"
                " returns or exchanges (the warranty still"
                " applies)")
        earlier = self._one(
            "SELECT * FROM returns WHERE order_id = ? AND sku = ?"
            " AND kind = ?", oid, p["sku"], kind)
        if earlier:
            code = ("exchange_used" if exchange
                    else "return_exists")
            raise ServiceError(
                code, f"{earlier['return_id']} already covers"
                f" {p['sku']} on {oid}")
        if exchange and p["category"] != "boots":
            raise ServiceError(
                "exchange_not_allowed",
                "only footwear can be exchanged for another size;"
                " return the item and order the new one")
        if exchange and days > EXCHANGE_DAYS:
            raise ServiceError(
                "outside_exchange_window",
                f"delivered {days} days ago; size exchanges are"
                f" possible within {EXCHANGE_DAYS} days")
        if not exchange and days > RETURN_DAYS:
            raise ServiceError(
                "outside_window",
                f"delivered {days} days ago; returns are accepted"
                f" within {RETURN_DAYS} days of delivery (a fault"
                " may still be covered by the warranty)")
        free = exchange or bool(FREE_RETURN.search(str(reason)))
        fee = 0.0 if free else db.RETURN_FEE
        rid = self._next_id("returns", "return_id", "R")
        label = f"PP{self._codes.randint(10**9, 10**10 - 1)}"
        with self._db:
            self._db.execute(
                "INSERT INTO returns VALUES (?,?,?,?,?,?,?,?,?)",
                (rid, oid, p["sku"], kind, str(reason), fee,
                 label, "label_sent", _stamp(clock.now())))
        value = db.money(line["quantity"] * line["unit_price"])
        return {"return_id": rid, "order_id": oid,
                "sku": p["sku"], "kind": kind,
                "status": "label_sent", "label": label,
                "carrier": db.CARRIERS["standard"], "fee": fee,
                "refund_estimate": (None if exchange else
                                    db.money(value - fee)),
                "days_since_delivery": days}

    @service
    def create_ticket(self, email: str, subject: str, body: str,
                      priority: str = "normal") -> dict:
        """Open a support ticket (escalations, follow-ups)."""
        address = self._email(email)
        if priority not in PRIORITIES:
            raise ServiceError("bad_request",
                               f"priority must be one of"
                               f" {', '.join(PRIORITIES)}")
        if not str(subject).strip() or not str(body).strip():
            raise ServiceError("bad_request",
                               "subject and body are required")
        cust = self._one("SELECT customer_id FROM customers"
                         " WHERE email = ?", address)
        tid = self._next_id("tickets", "ticket_id", "T")
        now = _stamp(clock.now())
        with self._db:
            self._db.execute(
                "INSERT INTO tickets (ticket_id, created_at,"
                " email,"
                " customer_id, channel, subject, body, priority,"
                " status) VALUES (?,?,?,?,?,?,?,?,?)",
                (tid, now, address,
                 cust["customer_id"] if cust else None, "agent",
                 str(subject), str(body), priority, "open"))
        return {"ticket_id": tid, "status": "open",
                "priority": priority, "email": address,
                "created_at": now}

    @service
    def send_email(self, to: str, subject: str,
                   body: str) -> dict:
        """Queue an email to a customer (kept in the outbox)."""
        address = self._email(to)
        mid = self._next_id("outbox", "message_id", "M")
        now = _stamp(clock.now())
        with self._db:
            self._db.execute(
                "INSERT INTO outbox VALUES (?, ?, ?, ?, ?)",
                (mid, address, str(subject), str(body), now))
        return {"message_id": mid, "to": address,
                "subject": str(subject), "status": "queued",
                "sent_at": now}

    @service
    def search_handbook(self, query: str,
                        k: int = 4) -> list[dict]:
        """Keyword (BM25) search over the handbook."""
        k = max(1, min(int(k), 10))
        return handbook.search(str(query), k)

    @service
    def run_sql(self, query: str) -> list[dict]:
        """Run one read-only SELECT; returns at most 200 rows."""
        sql = str(query).strip().rstrip(";").strip()
        if ";" in sql:
            raise ServiceError("not_read_only",
                               "one statement at a time")
        if not re.match(r"(?is)(select|with)\b", sql):
            raise ServiceError(
                "not_read_only",
                "only a SELECT statement is allowed")
        self._db.set_authorizer(_read_only)
        try:
            rows = self._db.execute(sql).fetchmany(MAX_ROWS)
        except sqlite3.DatabaseError as e:
            if "not authorized" in str(e):
                raise ServiceError(
                    "not_read_only",
                    "the query tries to change data")
            raise ServiceError("sql_error", str(e))
        finally:
            self._db.set_authorizer(None)
        return [dict(r) for r in rows]


def _stamp(t: datetime) -> str:
    """A virtual timestamp to the millisecond."""
    return t.isoformat(timespec="milliseconds")
