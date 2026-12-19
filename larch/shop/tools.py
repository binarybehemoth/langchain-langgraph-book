"""The shop's services as LangChain tools.

ALL holds the thirteen tools, READ_ONLY the nine that change
nothing, SUPPORT the twelve a support agent gets (all but
run_sql). Tools call the default shop (larch.shop.default(),
which larch.reset() replaces) unless make_tools(shop) binds them
to one shop. A ServiceError becomes a ToolException whose text
starts with the error code; handle_tool_error is on, so the
model sees "needs_approval: ..." instead of a crash.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Literal

from langchain.tools import BaseTool, ToolException, tool
from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

from larch import shop as _shop
from larch.shop.services import ServiceError, Shop

Category = Literal[
    "tents", "sleeping-bags", "sleeping-pads", "packs", "boots",
    "stoves", "cookware", "lights", "electronics", "apparel",
    "water", "accessories"]
Priority = Literal["low", "normal", "high", "urgent"]

READ_ONLY_NAMES = (
    "search_products", "get_product", "check_stock", "get_order",
    "track_shipment", "get_customer", "list_orders",
    "search_handbook", "run_sql")
SUPPORT_NAMES = (
    "search_products", "get_product", "check_stock", "get_order",
    "track_shipment", "get_customer", "list_orders",
    "refund_order", "create_return", "create_ticket",
    "send_email", "search_handbook")


def _functions(shop: Shop | None) -> dict[str, Callable]:
    """Plain functions, one per service, with good docstrings."""

    def run(name: str, **kwargs: Any) -> Any:
        target = shop if shop is not None else _shop.default()
        try:
            return getattr(target, name)(**kwargs)
        except ServiceError as e:
            raise ToolException(f"{e.code}: {e.message}") from e

    def search_products(query: str,
                        category: Category | None = None,
                        max_price: float | None = None,
                        limit: int = 5) -> dict:
        """Search the product catalog by keywords.

        Returns the best matches with SKU, name, price, rating
        and whether they are in stock.

        Args:
            query: Words to look for, e.g. "two person tent".
            category: Optional product category to search in.
            max_price: Optional highest price in USD.
            limit: How many products to return (1 to 20).
        """
        return {"products": run(
            "search_products", query=query, category=category,
            max_price=max_price, limit=limit)}

    def get_product(sku: str) -> dict:
        """Get one product: details, price, warranty, stock and
        the two newest customer reviews.

        Args:
            sku: Product SKU such as STV-3310.
        """
        return run("get_product", sku=sku)

    def check_stock(sku: str) -> dict:
        """Check how many units of a product are in stock and
        when it will be restocked.

        Args:
            sku: Product SKU such as TNT-2041.
        """
        return run("check_stock", sku=sku)

    def get_order(order_id: str) -> dict:
        """Look up an order: items, status, totals, payment,
        refunds, delivery date and days since delivery.

        Only use it after the customer has given both the order
        id and the email address on the order, and check that
        the email matches.

        Args:
            order_id: Order id such as LL-10423.
        """
        return run("get_order", order_id=order_id)

    def track_shipment(order_id: str) -> dict:
        """Track an order's parcel: carrier, tracking code,
        status, scan events, ETA and days since the last scan.

        Args:
            order_id: Order id such as LL-12006.
        """
        return run("track_shipment", order_id=order_id)

    def get_customer(email: str) -> dict:
        """Look up a customer account by email: name, Lantern
        Club points, vouchers and number of orders.

        Args:
            email: The customer's email address.
        """
        return run("get_customer", email=email)

    def list_orders(email: str, limit: int = 5) -> dict:
        """List a customer's most recent orders, newest first.

        Args:
            email: The customer's email address.
            limit: How many orders to return (1 to 50).
        """
        return {"orders": run("list_orders", email=email,
                              limit=limit)}

    def refund_order(order_id: str, amount: float, reason: str,
                     idempotency_key: str | None = None,
                     approved_by: str | None = None) -> dict:
        """Refund money on an order to its original payment
        method.

        Agents may refund up to USD 100.00 per order. Larger
        refunds need approved_by: a supervisor (up to USD
        500.00) or a manager (above). Pass an idempotency_key to
        make retries safe.

        Args:
            order_id: Order id such as LL-10423.
            amount: Amount to refund in USD, e.g. 54.00.
            reason: Short reason, e.g. "defective igniter".
            idempotency_key: Optional unique key; repeating a
                call with the same key refunds only once.
            approved_by: Name or staff id of the approver, only
                for refunds above USD 100.00.
        """
        return run("refund_order", order_id=order_id,
                   amount=amount, reason=reason,
                   idempotency_key=idempotency_key,
                   approved_by=approved_by)

    def create_return(order_id: str, sku: str,
                      reason: str) -> dict:
        """Start a return for one item of a delivered order and
        email a prepaid label. For boots, a reason containing
        "exchange" asks for a size exchange instead.

        Args:
            order_id: Order id such as LL-11318.
            sku: SKU of the item to send back.
            reason: Why it goes back, e.g. "did not fit" or
                "defective"; faulty or wrong items ship free.
        """
        return run("create_return", order_id=order_id, sku=sku,
                   reason=reason)

    def create_ticket(email: str, subject: str, body: str,
                      priority: Priority = "normal") -> dict:
        """Open a support ticket for a human colleague, e.g. to
        ask a supervisor to approve a refund or to trace a lost
        parcel.

        Args:
            email: The customer's email address.
            subject: One-line summary.
            body: What happened and what is needed.
            priority: low, normal, high or urgent.
        """
        return run("create_ticket", email=email, subject=subject,
                   body=body, priority=priority)

    def send_email(to: str, subject: str, body: str) -> dict:
        """Send an email to the customer (queued in the outbox).

        Args:
            to: The customer's own email address.
            subject: Subject line.
            body: Plain-text message.
        """
        return run("send_email", to=to, subject=subject,
                   body=body)

    def search_handbook(query: str, k: int = 4) -> dict:
        """Search the shop's handbook (policies, guides and
        internal procedures) by keywords.

        Returns document ids, titles, snippets and scores; cite
        the ids you use.

        Args:
            query: What to look for, e.g. "return window boots".
            k: How many documents to return (1 to 10).
        """
        return {"results": run("search_handbook", query=query,
                               k=k)}

    def run_sql(query: str) -> dict:
        """Run one read-only SQL SELECT on the shop database
        (SQLite) and return at most 200 rows.

        Args:
            query: A single SELECT statement.
        """
        return {"rows": run("run_sql", query=query)}

    fns = [search_products, get_product, check_stock, get_order,
           track_shipment, get_customer, list_orders,
           refund_order, create_return, create_ticket,
           send_email, search_handbook, run_sql]
    return {f.__name__: f for f in fns}


def make_tools(shop: Shop | None = None,
               handle_errors: bool = True,
               names: tuple[str, ...] | None = None,
               ) -> list[BaseTool]:
    """Tools bound to shop (None: the default shop).

    names selects and orders them, for example SUPPORT_NAMES
    or READ_ONLY_NAMES (None: all thirteen).
    """
    out = []
    for fn in _functions(shop).values():
        t = tool(fn, parse_docstring=True)
        t.description = " ".join(t.description.split())
        t.handle_tool_error = handle_errors
        out.append(t)
    return out if names is None else _pick(out, names)


def _pick(tools: list[BaseTool],
          names: tuple[str, ...]) -> list[BaseTool]:
    by_name = {t.name: t for t in tools}
    return [by_name[n] for n in names]


ALL = make_tools()
READ_ONLY = _pick(ALL, READ_ONLY_NAMES)
SUPPORT = _pick(ALL, SUPPORT_NAMES)


# ---------------------------------------------------------------
# The tool-design experiment: same tools, poor names and texts
# ---------------------------------------------------------------

BAD_NAMES = {  # canonical name -> (vague name, vague text)
    "search_products": ("tool_a", "Finds stuff."),
    "get_product": ("tool_b", "Gets info about an item."),
    "check_stock": ("tool_c", "Checks an item."),
    "get_order": ("tool_d", "Does things with orders."),
    "track_shipment": ("tool_e", "Another order tool."),
    "get_customer": ("tool_f", "Looks up a person."),
    "list_orders": ("tool_g", "Lists things."),
    "refund_order": ("tool_h", "Handles money for orders."),
    "create_return": ("tool_i", "Starts a process for an item."),
    "create_ticket": ("tool_j", "Makes a record."),
    "send_email": ("tool_k", "Sends something."),
    "search_handbook": ("tool_l", "Searches."),
    "run_sql": ("tool_m", "Runs a query."),
}


def bad_descriptions(shop: Shop | None = None,
                     names: tuple[str, ...] = SUPPORT_NAMES
                     ) -> list[BaseTool]:
    """The same tools with vague names, descriptions and no
    argument descriptions (BAD_NAMES maps them back)."""
    fns = _functions(shop)
    out = []
    for name in names:
        vague, text = BAD_NAMES[name]
        t = tool(vague, description=text)(fns[name])
        t.handle_tool_error = True
        out.append(t)
    return out


# ---------------------------------------------------------------
# The many-tools experiment: plausible distractors
# ---------------------------------------------------------------

# name, description, [(argument, type, description)], answer
DISTRACTORS: list[tuple[str, str, list[tuple], str]] = [
    ("get_weather", "Get the weather forecast for a city.",
     [("city", str, "City name")],
     "Partly cloudy, high 12 C, low 3 C"),
    ("convert_currency", "Convert an amount between currencies.",
     [("amount", float, "Amount"),
      ("from_currency", str, "ISO code, e.g. USD"),
      ("to_currency", str, "ISO code, e.g. EUR")],
     "Converted at the daily reference rate"),
    ("book_meeting", "Book a meeting in the team calendar.",
     [("title", str, "Meeting title"),
      ("date", str, "Date, YYYY-MM-DD"),
      ("attendees", str, "Comma-separated emails")],
     "Meeting booked"),
    ("translate_text", "Translate text into another language.",
     [("text", str, "Text"),
      ("target_language", str, "Language name")],
     "Translation ready"),
    ("get_stock_price", "Get the latest price of a stock.",
     [("symbol", str, "Ticker symbol")],
     "Market data unavailable outside trading hours"),
    ("set_reminder", "Set a reminder for yourself.",
     [("text", str, "Reminder text"),
      ("when", str, "Date and time")], "Reminder set"),
    ("search_web", "Search the public web.",
     [("query", str, "Search words")],
     "Web search is disabled in this environment"),
    ("get_news", "Get recent news headlines on a topic.",
     [("topic", str, "Topic")], "No headlines today"),
    ("calculate_route", "Plan a driving route between places.",
     [("origin", str, "Start"), ("destination", str, "End")],
     "Route: 212 km, about 2 h 40 min"),
    ("get_exchange_rates", "List exchange rates for a currency.",
     [("base", str, "ISO code")], "Rates as of this morning"),
    ("create_calendar_event", "Add an event to a calendar.",
     [("title", str, "Title"), ("start", str, "Start time"),
      ("end", str, "End time")], "Event created"),
    ("send_sms", "Send a text message to a phone number.",
     [("phone", str, "Phone number"), ("text", str, "Message")],
     "SMS queued"),
    ("lookup_zip_code", "Find the city for a US ZIP code.",
     [("zip_code", str, "Five-digit ZIP code")],
     "ZIP code found"),
    ("get_time_zone", "Get the time zone of a city.",
     [("city", str, "City name")], "Time zone found"),
    ("summarize_document", "Summarize a document from a URL.",
     [("url", str, "Address of the document")],
     "Summary unavailable: no network access"),
    ("generate_invoice", "Generate a PDF invoice for an order.",
     [("order_id", str, "Order id")], "Invoice generated"),
    ("issue_store_credit",
     "Give a customer store credit on their account.",
     [("email", str, "Customer email"),
      ("amount", float, "Credit in USD")],
     "Store credit is not offered by this shop"),
    ("update_shipping_address",
     "Change the delivery address of an order.",
     [("order_id", str, "Order id"),
      ("address", str, "New address")],
     "Address changes need the customer's own login"),
    ("schedule_pickup", "Schedule a carrier pickup for a parcel.",
     [("order_id", str, "Order id"), ("date", str, "Date")],
     "Pickups are booked by the warehouse"),
    ("get_supplier_info", "Get contact details of a supplier.",
     [("brand", str, "Brand name")], "Supplier record found"),
    ("check_warehouse_temperature",
     "Read the temperature sensor of a warehouse zone.",
     [("zone", str, "Zone letter")], "18 C, normal"),
    ("list_employees", "List the employees of a team.",
     [("team", str, "Team name")], "Team list found"),
    ("request_time_off", "Request vacation days for an employee.",
     [("employee", str, "Name"), ("start", str, "First day"),
      ("end", str, "Last day")], "Request sent to HR"),
    ("get_sales_report", "Get the monthly sales report.",
     [("month", str, "Month, YYYY-MM")], "Report generated"),
    ("create_purchase_order", "Order stock from a supplier.",
     [("sku", str, "SKU"), ("quantity", int, "Units")],
     "Purchase order drafted"),
    ("get_product_recommendations",
     "Recommend products for a customer.",
     [("email", str, "Customer email")],
     "Recommendations are shown on the website"),
    ("apply_discount_code", "Apply a discount code to an order.",
     [("order_id", str, "Order id"), ("code", str, "Code")],
     "The code is not valid"),
    ("cancel_subscription", "Cancel a customer's subscription.",
     [("email", str, "Customer email")],
     "No subscription found"),
    ("get_loyalty_tier", "Get a customer's membership tier.",
     [("email", str, "Customer email")],
     "The club has no tiers"),
    ("check_fraud_score", "Get the fraud risk score of an order.",
     [("order_id", str, "Order id")], "Risk score: low"),
    ("log_inventory_count", "Record a manual stock count.",
     [("sku", str, "SKU"), ("quantity", int, "Units counted")],
     "Count recorded"),
    ("post_to_social_media", "Publish a post on social media.",
     [("text", str, "Post text")], "Post scheduled"),
    ("get_trail_conditions", "Get current conditions of a trail.",
     [("trail", str, "Trail name")], "No recent reports"),
    ("get_sunrise_time", "Get sunrise and sunset times.",
     [("city", str, "City"), ("date", str, "Date")],
     "Sunrise 07:31, sunset 16:29"),
    ("find_campsites", "Find campsites in a region.",
     [("region", str, "Region or park")],
     "Several campsites found"),
    ("estimate_shipping_cost",
     "Estimate a carrier's price for a parcel.",
     [("weight_g", int, "Weight in grams"),
      ("country", str, "Destination country")],
     "Carrier estimate only, not the shop's shipping fee"),
    ("open_chat_transcript",
     "Open the chat transcript of a ticket.",
     [("ticket_id", str, "Ticket id")], "Transcript archived"),
    ("export_customer_data",
     "Export all data held on a customer.",
     [("email", str, "Customer email")],
     "Exports are handled by the Privacy Lead"),
    ("reset_password", "Send a password reset link.",
     [("email", str, "Customer email")],
     "Reset links are sent from the website"),
    ("get_holiday_calendar", "List public holidays of a year.",
     [("year", int, "Year")], "Holiday calendar found"),
]


def _distractor(name: str, text: str, args: list[tuple],
                answer: str) -> BaseTool:
    fields = {a: (typ, Field(description=d))
              for a, typ, d in args}
    schema = create_model(f"{name}_args", **fields)

    def run(**kwargs: Any) -> dict:
        # Deterministic, harmless and of no use to the shop.
        key = json.dumps(kwargs, sort_keys=True, default=str)
        ref = hashlib.sha256((name + key).encode()).hexdigest()
        return {"tool": name, "result": answer,
                "reference": ref[:8]}

    return StructuredTool.from_function(
        func=run, name=name, description=text,
        args_schema=schema)


def many(n: int, shop: Shop | None = None) -> list[BaseTool]:
    """n tools: the SUPPORT tools first, then distractors.

    many(40) binds the twelve real tools and 28 distractors.
    """
    real = (SUPPORT if shop is None else
            _pick(make_tools(shop), SUPPORT_NAMES))
    extra = [_distractor(*row) for row in DISTRACTORS]
    pool = list(real) + extra
    if not 1 <= n <= len(pool):
        raise ValueError(f"n must be between 1 and {len(pool)}")
    return pool[:n]
