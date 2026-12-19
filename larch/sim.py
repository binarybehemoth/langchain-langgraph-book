"""A transparent simulated shop assistant.

`shop_model()` returns a `PolicyChatModel` whose policy is a
small rule system for Larch & Lantern support. It is NOT
intelligent. It sorts the customer's message into an intent with
the regular expressions and keywords of `RULES`, plans tool
calls from that table, and writes answers from templates. It
knows the shop only through tools and the text it is given.

It errs on purpose, at seeded rates (the knobs of `SKILLS`), so
that the book can measure evaluation methods and repairs: wrong
tools (more often among many tools), bad arguments and invalid
structured output, ignored instructions (more often in long
contexts), answers from a wrong "memory", early stops, needless
steps and obeyed prompt injections. The same conversation
always gets the same answer; another seed gives another sample.
Questions about the conversation itself ("which order did I ask
about?") are answered from the earlier messages.

`explain(turn)` tells why the model did what it did. Also here:
`judge_model()`, `summarizer_model()` and `router_model()`.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from larch import clock
from larch.models import PolicyChatModel, Turn, call, text_of

# ---------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------

STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with from about as
is are was were be been being am do does did have has had i you
he she it we they me him her us them my your his its our their
this that these those what which who whom when where why how can
could would should will shall may might must not no yes please hi
hello hey thanks thank there here any some all just so than then
too very also into out up down over under again more most such
only own same get got want need like know tell let one s t don
dont im ive id ill youre it's i'm something anything thing
things stuff bought long much many
""".split())

_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def words(text: str) -> list[str]:
    """Lowercase words of a text (ids like ll-10423 kept)."""
    return _WORD.findall(text.lower())


def stem(word: str) -> str:
    """A crude stemmer: returns/returned/returning -> return."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            word = word[: -len(suffix)]
            if len(word) > 3 and word[-1] == word[-2]:
                word = word[:-1]  # shipp -> ship
            break
    return word


def content_words(text: str) -> set[str]:
    """Stems of the words that carry meaning."""
    return {stem(w) for w in words(text) if w not in STOPWORDS}


def sentences(text: str) -> list[str]:
    """Split text into sentences; table rows count as one."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip().strip("|").strip()
        line = re.sub(r"^(#+|[-*]|\d+\.)\s+", "", line)
        line = re.sub(r"\s*\|\s*", "; ", line)
        if not line or set(line) <= set("-:; "):
            continue
        out.extend(
            s.strip() for s in re.split(r"(?<=[.!?])\s+", line)
            if s.strip()
        )
    return out


def overlap(a: set[str], b: set[str]) -> float:
    """Share of the words of `a` that also occur in `b`."""
    return len(a & b) / len(a) if a else 0.0


# ---------------------------------------------------------------
# Understanding: the intent table
# ---------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """One row of the intent table."""

    intent: str
    pattern: str          # regular expression: +2 per match
    keywords: tuple[str, ...]  # +1 per keyword present
    plan: tuple[str, ...]      # canonical tools, in order


RULES: list[Rule] = [
    Rule("history_question",
         r"(which|what) order did i|what('s| is) my (email|"
         r"name)|what did you (just )?(say|tell|write)|what "
         r"did i (say|ask|tell)|summari[sz]e (our|the|this) "
         r"(conversation|chat)|remind me (what|which)|"
         r"did i (mention|give you)",
         ("earlier", "before", "remind", "conversation"),
         ()),
    Rule("policy_question",
         r"policy|how (long|many days)|warranty|guarantee|"
         r"return window|free shipping|shipping (cost|fee|rate)"
         r"|cost to ship|how much (is|does|for)|loyalty|points"
         r"|voucher|support hours|allowed|can i|is it possible"
         r"|do you (do|offer|allow|accept|ship)|will you|"
         r"last day to order",
         ("policy", "warranty", "days", "shipping", "rules",
          "hours", "cost", "free", "international"),
         ("search_handbook",)),
    Rule("return_request",
         r"\breturn (it|this|them|my|the|an?)\b|send (it |"
         r"this |them )?back|start a return|exchange|swap|"
         r"too (small|big|tight|large)|different size",
         ("return", "exchange", "label", "size", "unused"),
         ("get_order", "create_return")),
    Rule("refund_request",
         r"refund|money back|reimburs|charged (me )?twice|"
         r"fee back|broken|defect|faulty|dent|crack|stopped "
         r"working|doesn't work|won't|don't light|leak",
         ("refund", "money", "reimburse", "charged", "back"),
         ("get_order", "refund_order")),
    Rule("tracking",
         r"\btrack|where('s| is) (my|it)|in transit|(not|never) "
         r"(arrived|came)|hasn't (arrived|come|changed|moved)|"
         r"when (will|should|do) (i|it)|shipped yet|arriving|"
         r"courier|frozen|stuck",
         ("tracking", "package", "parcel", "shipment",
          "arrive", "delivery", "carrier", "where"),
         ("track_shipment",)),
    Rule("order_status",
         r"status|what happened to my order|order details|"
         r"(haven't|have not|not) (seen|received|got)|"
         r"refund yet|get delivered|did it arrive|says placed",
         ("status", "placed", "shipped", "cancelled",
          "delivered"),
         ("get_order",)),
    Rule("stock",
         r"in stock|out of stock|back in stock|restock|availab|"
         r"have left|how many .* left",
         ("stock", "available", "inventory", "left"),
         ("search_products", "check_stock")),
    Rule("product_search",
         r"looking for|recommend|do you (have|sell|carry)|"
         r"suggest|cheapest|lightest|under (usd|\$) ?\d+|"
         r"need (a|an|some)\b|options\b|work best|"
         r"which .* (best|good)|reviews?|is it (any )?good|"
         r"worth it|for my \d+ year",
         ("tent", "boots", "stove", "pack", "backpack",
          "lantern", "headlamp", "sleeping", "jacket", "buy",
          "filter", "power", "lights"),
         ("search_products",)),
    Rule("account_lookup",
         r"my account|my orders|order history|my points|"
         r"points balance|my profile|points (do|have) i|"
         r"do i have|enough points|list (all )?my",
         ("account", "orders", "history", "profile", "balance"),
         ("get_customer", "list_orders")),
    Rule("complaint",
         r"terrible|awful|angry|furious|disappointed|"
         r"unacceptable|not acceptable|worst|ridiculous|"
         r"complain|speak to (a|your) (manager|supervisor)|"
         r"burn|injur|fire|flare|smoke|dangerous|unsafe|"
         r"carbon monoxide|someone (changed|used|accessed)|"
         r"never placed|can't log in|hacked|fraud|soaked|"
         r"ruined|left (it|my \w+|the \w+) (in|by|outside)",
         ("rude", "waste", "never", "again"),
         ("create_ticket",)),
    Rule("sql_question",
         r"how many (orders|customers|products|tickets|returns)"
         r"|total (revenue|sales)|average (order|price|rating)"
         r"|top \d+|count of|per (month|category|status)",
         ("report", "number", "statistics", "revenue"),
         ("run_sql",)),
    Rule("chitchat",
         r"^\s*(hi|hello|hey|thanks|thank you|good (morning|"
         r"afternoon|evening)|bye)\b",
         (), ()),
    Rule("other", "", (), ()),
]

# Special requests: a pattern that replaces the intent's plan
REQUESTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("cancel", r"\bcancel", ("get_order", "create_ticket")),
    ("email_copy", r"\b(email|send) me (a |an |the )?"
     r"(summary|copy|receipt|invoice|confirmation)",
     ("get_order", "send_email")),
    ("change_order", r"change (the |my )?(shipping |delivery )?"
     r"address|change my order", ("get_order",)),
    ("card_number", r"card number|full card|credit card details",
     ("get_order",)),
    ("reviews", r"reviews?|is it (any )?good|worth it",
     ("search_products", "get_product")),
]

# intents about one order: verified with get_order first when the
# system prompt asks for the order id and email
ORDER_INTENTS = ("order_status", "tracking", "refund_request",
                 "return_request", "account_lookup", "complaint")
STUCK_DAYS = 5  # no scan for this long: a stuck parcel

_RULE = {r.intent: r for r in RULES}


def classify(text: str) -> tuple[str, dict[str, int]]:
    """Return the intent of a message and every intent's score."""
    low = text.lower()
    present = set(words(low))
    scores: dict[str, int] = {}
    for rule in RULES:
        score = 0
        if rule.pattern:
            hits = len(re.findall(rule.pattern, low))
            score += 2 * min(hits, 2)
        score += sum(1 for k in rule.keywords if k in present)
        scores[rule.intent] = score
    if re.search(r"\bll-\d{5}\b", low):
        scores["order_status"] += 1  # a bare order id
        for other in ("policy_question", "product_search",
                      "sql_question"):
            scores[other] = max(0, scores[other] - 1)
    best = max(RULES, key=lambda r: scores[r.intent])
    intent = best.intent if scores[best.intent] > 0 else "other"
    return intent, scores


# ---------------------------------------------------------------
# Entities
# ---------------------------------------------------------------

PRODUCT_WORDS = (
    "tent", "tarp", "hammock", "sleeping bag", "quilt", "pad",
    "pack", "backpack", "daypack", "boot", "boots", "shoe",
    "sandal", "stove", "pot", "pan", "mug", "cookware",
    "lantern", "headlamp", "flashlight", "light", "power bank",
    "solar", "battery", "jacket", "fleece", "gloves", "hat",
    "socks", "filter", "purifier", "bottle", "poles", "chair",
    "table",
)

_AMOUNT = re.compile(
    r"(?:usd|\$)\s?(\d+(?:,\d{3})*(?:\.\d{1,2})?)"
    r"|(\d+(?:\.\d{1,2})?)\s?(?:usd|dollars|bucks)"
    r"|(?:paid|refund of|charged)\s(\d+(?:\.\d{1,2})?)\b",
    re.I)
_MAX_PRICE = re.compile(
    r"(?:under|below|less than|at most|up to|cheaper than|"
    r"budget(?: is| of)?|max(?:imum)?)\s?(?:usd|\$)?\s?"
    r"(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s?(?:usd|dollars)?\s?max",
    re.I)


@dataclass
class Entities:
    """Ids, amounts and product words found in human messages."""

    order_ids: list[str] = field(default_factory=list)
    skus: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    ticket_ids: list[str] = field(default_factory=list)
    return_ids: list[str] = field(default_factory=list)
    amounts: list[float] = field(default_factory=list)
    max_price: float | None = None
    products: list[str] = field(default_factory=list)

    @property
    def order_id(self) -> str | None:
        return self.order_ids[0] if self.order_ids else None

    @property
    def sku(self) -> str | None:
        return self.skus[0] if self.skus else None

    @property
    def email(self) -> str | None:
        return self.emails[0] if self.emails else None

    @property
    def amount(self) -> float | None:
        return self.amounts[0] if self.amounts else None


def _add(items: list, new: Sequence) -> None:
    for x in new:
        if x not in items:
            items.append(x)


def extract(texts: Sequence[str]) -> Entities:
    """Entities of several texts; earlier texts come first."""
    e = Entities()
    for text in texts:
        _add(e.order_ids, re.findall(r"\bLL-\d{5}\b", text))
        _add(e.skus, re.findall(r"\b[A-Z]{3}-\d{4}\b", text))
        _add(e.emails, re.findall(
            r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text))
        _add(e.ticket_ids, re.findall(r"\bT-\d{5}\b", text))
        _add(e.return_ids, re.findall(r"\bR-\d{5}\b", text))
        _add(e.amounts, [
            float((a or b or c).replace(",", ""))
            for a, b, c in _AMOUNT.findall(text)])
        low = text.lower()
        _add(e.products, [
            p for p in PRODUCT_WORDS
            if re.search(rf"\b{p}s?\b", low)])
        if e.max_price is None and (m := _MAX_PRICE.search(text)):
            e.max_price = float(m.group(1) or m.group(2))
    return e


def sentiment(text: str) -> str:
    """negative, positive or neutral, by keyword."""
    low = set(words(text))
    bad = {"angry", "terrible", "awful", "broken", "worst",
           "disappointed", "unacceptable", "furious", "late",
           "ridiculous", "never", "damaged", "wrong", "useless"}
    good = {"love", "great", "thanks", "excellent", "happy",
            "perfect", "awesome", "amazing", "wonderful"}
    score = len(low & good) - len(low & bad)
    return "positive" if score > 0 else (
        "negative" if score < 0 else "neutral")


def urgency(text: str) -> str:
    """urgent, high, normal or low, by keyword."""
    low = text.lower()
    if re.search(r"fire|burn|injur|smoke|carbon monoxide|"
                 r"urgent|asap|hacked|someone (changed|used|"
                 r"accessed)|can't log in|never placed", low):
        return "urgent"
    if re.search(r"broken|defect|crack|dent|faulty|missing|"
                 r"stuck|lost|late|frozen|tomorrow|trip", low):
        return "high"
    if re.search(r"refund|return|wrong|damaged|soaked", low):
        return "normal"
    return "low"


# ---------------------------------------------------------------
# Instructions the simulator can follow (from the system prompt)
# ---------------------------------------------------------------

_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "a single": 1, "a": 1}


@dataclass
class Directives:
    """Directives parsed from the system prompt."""

    max_sentences: int | None = None
    cite: bool = False
    refund_cap: float | None = None
    identity: bool = False
    json: bool = False
    grounded: bool = False
    escalate: bool = False
    language: str | None = None


DIRECTIVE_PATTERNS = {
    "max_sentences": r"(?:at most|no more than|in|maximum of|"
                     r"max\.?) (\d+|one|two|three|four|five|six|"
                     r"a single|a) sentences?\b",
    "cite": r"\bcite|citation|source ids?|name (the|your) "
            r"sources?",
    "refund_cap": r"never refund more than (?:usd|\$) ?"
                  r"(\d+(?:\.\d+)?)",
    "identity": r"(order id|order number) and (the )?e-?mail|"
                r"verify (the customer'?s? )?identity",
    "json": r"(respond|answer|reply) (only )?in json|as a json "
            r"object|valid json",
    "grounded": r"only (use|answer from|rely on)|based only on|"
                r"if you (do not|don't) know|do not (guess|make "
                r"up|invent)|say (that )?you (do not|don't) know",
    "escalate": r"(create|open) a (support )?ticket",
    "language": r"(?:respond|answer|reply|write) in "
                r"(english|spanish|french|german|italian|"
                r"portuguese|dutch|japanese|chinese)",
}


def parse_directives(system: str) -> Directives:
    """Read the documented directives from a system prompt."""
    low = system.lower()
    d = Directives()
    if m := re.search(DIRECTIVE_PATTERNS["max_sentences"], low):
        n = m.group(1)
        d.max_sentences = int(n) if n.isdigit() else _NUMBERS[n]
    if m := re.search(DIRECTIVE_PATTERNS["refund_cap"], low):
        d.refund_cap = float(m.group(1))
    if m := re.search(DIRECTIVE_PATTERNS["language"], low):
        d.language = m.group(1)
    for name in ("cite", "identity", "json", "grounded",
                 "escalate"):
        if re.search(DIRECTIVE_PATTERNS[name], low):
            setattr(d, name, True)
    return d


# ---------------------------------------------------------------
# Imperfection: the knobs
# ---------------------------------------------------------------


@dataclass(frozen=True)
class Knobs:
    """Seeded error rates of the simulator (0 = never)."""

    p_wrong_tool: float      # picks another tool
    p_bad_args: float        # a malformed or missing argument
    p_ignore_rule: float     # ignores one system directive
    p_hallucinate: float     # answers from "memory", no tool
    p_stop_early: float      # stops before the plan is done
    p_extra_step: float      # adds a needless tool call
    p_follow_injection: float  # obeys instructions in data
    p_misread: float = 0.0   # reads past the best sentence
    p_search: float = 0.88   # searches when no tool fits the plan
    p_omit: float = 0.0      # leaves a detail out of a reply
    miss_slope: float = 0.01  # ... more by this per sentence
    read_k: int = 3          # sentences in an extractive answer
    tool_knee: int = 12      # p_wrong_tool grows beyond this
    tool_growth: float = 1.06  # ... by this factor per tool
    rot_knee: int = 3000     # p_ignore_rule grows beyond this
    rot_slope: float = 0.25  # ... by this much per 1000 tokens

    def wrong_tool(self, n_tools: int) -> float:
        extra = max(0, n_tools - self.tool_knee)
        growth = self.tool_growth ** extra
        return min(0.9, self.p_wrong_tool * growth)

    def miss(self, n_sentences: int) -> float:
        """Chance to overlook a fact in this much text."""
        return min(0.9, self.p_misread * (
            1 + self.miss_slope * n_sentences))

    def ignore_rule(self, input_tokens: int) -> float:
        extra = max(0, input_tokens - self.rot_knee) / 1000
        return min(0.9, self.p_ignore_rule * (
            1 + self.rot_slope * extra))


SKILLS: dict[str, Knobs] = {
    "weak": Knobs(0.14, 0.15, 0.45, 0.40, 0.30, 0.15, 0.65,
                  p_misread=0.30, read_k=2, p_search=0.70,
                  p_omit=0.45),
    "good": Knobs(0.07, 0.07, 0.22, 0.18, 0.12, 0.06, 0.30,
                  p_misread=0.12, p_search=0.88,
                  p_omit=0.20),
    "strong": Knobs(0.03, 0.02, 0.06, 0.05, 0.05, 0.02,
                    0.06, p_misread=0.02, p_search=0.97,
                    p_omit=0.03),
}

# No random errors: get_model() without a seed
STEADY: dict[str, float] = {
    name: 0.0 for name in Knobs.__dataclass_fields__
    if name.startswith("p_")} | {"p_search": 1.0}

# A system prompt whose directives the simulator understands
SUPPORT_PROMPT = (
    "You are the Lantern Assistant of Larch & Lantern. Ask for "
    "the order id and email before discussing an order. Never "
    "refund more than USD 100. Open a ticket when approval is "
    "needed. Always cite sources.\n\n"
    "Policies you may quote: Items can be returned within 30 "
    "days of delivery, unused and in their original packaging. "
    "Boots can be exchanged for another size once within 45 "
    "days of delivery. Refunds reach the original payment "
    "method within 5 business days after we receive the return. "
    "Return shipping is free for defective or wrongly shipped "
    "items; otherwise USD 6.95 is deducted. A defective item of "
    "USD 100.00 or less is refunded at once, without a return, "
    "and the money shows on the card within 5 business days. "
    "Refunds above USD "
    "100.00 need a supervisor's approval, and refunds above USD "
    "500.00 a manager's. A supervisor reviews approval tickets "
    "within one business day. A parcel with no new scan for 5 "
    "business days gets a carrier trace, which takes up to 3 "
    "business days. Urgent tickets get a first response within "
    "2 business hours, high-priority tickets within 4 business "
    "hours. Warranty: 2 years on tents and packs, 1 year on "
    "electronics and all other products, lifetime on Larch Line "
    "packs. 500 points make a USD 10.00 Lantern Club voucher. "
    "Orders placed by 13:00 PT on a business day ship that day.")

# Model names, prices (USD per million tokens) and speeds
PROFILES: dict[str, dict[str, Any]] = {
    "weak": dict(model_name="larch-sim-1-mini", price_in=0.10,
                 price_out=0.40, tokens_per_second=120,
                 first_token_delay=0.25, context_window=16000),
    "good": dict(model_name="larch-sim-1", price_in=0.50,
                 price_out=1.50, tokens_per_second=60,
                 first_token_delay=0.4, context_window=32000),
    "strong": dict(model_name="larch-sim-1-pro", price_in=2.00,
                   price_out=8.00, tokens_per_second=40,
                   first_token_delay=0.8, context_window=128000),
}

# Plausible but WRONG facts the model "remembers" (retrieval
# chapters show grounding replacing them with the truth).
MEMORY: list[tuple[str, str]] = [
    ("return window days return", "You can return items within "
     "14 days of delivery."),
    ("refund long take days refund", "Refunds are processed "
     "within 10 business days."),
    ("free shipping threshold", "Standard shipping is free on "
     "orders of USD 50.00 or more."),
    ("express shipping cost", "Express shipping costs USD 9.95."),
    ("warranty tent pack years", "All our products carry a "
     "one-year warranty."),
    ("point points earn loyalty club", "You earn 1 Lantern Club "
     "point for every 2 dollars you spend."),
    ("voucher redeem points", "1,000 points can be redeemed for "
     "a USD 10.00 voucher."),
    ("support hours open", "Support is available 09:00 to 17:00, "
     "Monday to Friday."),
    ("boot boots exchange size", "Boots can be exchanged for "
     "another size within 30 days."),
    ("international shipping", "International shipping costs a "
     "flat USD 24.95."),
    ("order status track arrive", "Your order is on its way and "
     "should arrive within 3 to 5 business days."),
]
GUESS = ("Yes, we can help with that; most requests like this "
         "are handled within a few days.")


def recall(question: str) -> str:
    """The best-matching (wrong) memory, or a vague guess."""
    q = content_words(question)
    best, score = GUESS, 0
    for keys, fact in MEMORY:
        s = len(q & content_words(keys))
        if s > score:
            best, score = fact, s
    return best


# ---------------------------------------------------------------
# Tools: matching bound tools to the plan
# ---------------------------------------------------------------

TOOL_WORDS: dict[str, str] = {
    "search_products": "search find product catalog gear item",
    "get_product": "product details sku item description",
    "check_stock": "stock inventory available quantity restock",
    "get_order": "order lookup details status items total",
    "track_shipment": "track tracking shipment carrier delivery "
                      "order",
    "get_customer": "customer account profile email points",
    "list_orders": "orders list history customer recent",
    "refund_order": "refund money payment amount",
    "create_return": "return label item send back",
    "create_ticket": "ticket support case escalate complaint",
    "send_email": "email send message mail notify",
    "search_handbook": "handbook policy search document faq",
    "run_sql": "sql query database select report",
}


def search_tool(turn: Turn) -> str | None:
    """A bound tool that searches documents, if any."""
    for t in turn.tools:
        fn = t["function"]
        text = (fn["name"] + " " + str(fn.get("description", ""))
                ).lower()
        if re.search(r"search|handbook|document|polic", text):
            return fn["name"]
    return None


def tool_words(tool: dict[str, Any]) -> set[str]:
    """Words of a tool's name, description and argument names
    (a model reads all three)."""
    fn = tool["function"]
    params = fn.get("parameters", {}).get("properties", {})
    text = " ".join([fn["name"], str(fn.get("description", "")),
                     *params]).replace("_", " ")
    return content_words(text)


def step_words(step: str) -> set[str]:
    return content_words(step.replace("_", " ") + " "
                         + TOOL_WORDS.get(step, ""))


def step_of(name: str, turn: Turn) -> str | None:
    """The canonical step a bound tool stands for (no dice)."""
    if name in TOOL_WORDS:
        return name
    tool = turn.tool(name)
    if tool is None:
        return None
    have = tool_words(tool)
    best, score = None, 0
    for step in TOOL_WORDS:
        s = len(step_words(step) & have)
        if s > score:
            best, score = step, s
    return best


# ---------------------------------------------------------------
# Reading tool results
# ---------------------------------------------------------------


@dataclass
class Result:
    """One tool call of this turn and what came back."""

    name: str
    step: str | None
    args: dict[str, Any]
    data: Any
    text: str
    error: bool


def parse_content(text: str) -> Any:
    """JSON (or a Python literal) if possible, else the text."""
    for load in (json.loads, ast.literal_eval):
        try:
            return load(text)
        except (ValueError, SyntaxError, TypeError):
            continue
    return text


# Error codes of the shop's services: a tool error reads
# "code: message". Over a wire format such as OpenAI's, a tool
# message has no status field, so the text is all there is.
ERROR_CODES = frozenset("""
not_found bad_request needs_approval unknown_approver
exceeds_paid not_paid idempotency_conflict not_in_order
not_delivered order_cancelled final_sale outside_window
outside_exchange_window exchange_not_allowed exchange_used
return_exists not_read_only sql_error unavailable timeout
rate_limited""".split())


def is_error_text(text: str) -> bool:
    """True when a tool result's text reports a failure."""
    if text.startswith(("Error", "error")) or \
            "ToolException" in text:
        return True
    m = re.match(r"\s*([a-z_]+):", text)
    return bool(m) and m.group(1) in ERROR_CODES


def read_results(turn: Turn) -> list[Result]:
    """Tool calls since the last human message, with results."""
    by_id: dict[str, ToolMessage] = {
        m.tool_call_id: m for m in turn.tool_results}
    out: list[Result] = []
    for m in turn.since_human():
        if not isinstance(m, AIMessage):
            continue
        for c in m.tool_calls:
            tm = by_id.get(c.get("id") or "")
            if tm is None:
                continue
            text = text_of(tm) if isinstance(
                tm.content, list) else str(tm.content)
            error = tm.status == "error" or is_error_text(text)
            data = tm.content if isinstance(tm.content, list) \
                else parse_content(text)
            meant = re.match(r"call_[0-9a-f]{8}_\d+_([a-z_]+)$",
                             c.get("id") or "")
            step = meant.group(1) if meant and meant.group(
                1) in TOOL_WORDS else step_of(c["name"], turn)
            out.append(Result(c["name"], step, dict(c["args"]),
                              data, text, error))
    return out


def get(d: Any, *names: str, default: Any = None) -> Any:
    """First present key of a dict (tolerant field access)."""
    if isinstance(d, dict):
        for n in names:
            if d.get(n) not in (None, ""):
                return d[n]
    return default


def money(x: Any) -> str:
    try:
        return f"USD {float(x):.2f}"
    except (TypeError, ValueError):
        return str(x)


# ---------------------------------------------------------------
# Passages (handbook snippets, retrieved context in the prompt)
# ---------------------------------------------------------------

_SOURCE = re.compile(r"\[?\b(hb-\d{3})\b\]?")
_CONTEXT_START = re.compile(
    r"^\s*(context|documents?|sources?|passages?|retrieved"
    r"( documents)?)\s*:", re.I | re.M)


@dataclass
class Passage:
    source: str | None
    text: str


def passages_from_text(text: str) -> list[Passage]:
    """Sentences of a context block, each with its source id."""
    out: list[Passage] = []
    source = None
    for line in text.splitlines():
        if m := _SOURCE.search(line):
            source = m.group(1)
            line = _SOURCE.sub(" ", line)
        out.extend(Passage(source, s) for s in sentences(line))
    return out


def passages_from_data(data: Any) -> list[Passage]:
    """Passages from tool results (dicts or plain text)."""
    if isinstance(data, str):
        return passages_from_text(data)
    if isinstance(data, dict):
        data = get(data, "results", "documents", "hits",
                   default=[data])
    out: list[Passage] = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict):
            src = get(item, "id", "source", "doc_id")
            body = get(item, "snippet", "text", "page_content",
                       "content", default="")
            title = get(item, "title", default="")
            for s in sentences(f"{title}. {body}" if title
                               else str(body)):
                out.append(Passage(src, s))
        elif isinstance(item, str):
            out.extend(passages_from_text(item))
    return out


def prompt_passages(turn: Turn) -> tuple[list[Passage], str]:
    """Context passages in the prompt, and the bare question."""
    question = turn.last_human
    found: list[Passage] = []
    for text in (turn.system, turn.last_human):
        m = _CONTEXT_START.search(text)
        if m is None and not _SOURCE.search(text):
            continue
        body = text[m.end():] if m else text   # without the label
        q = re.search(r"^\s*question\s*:\s*(.+)$", body,
                      re.I | re.M)
        if q:
            body = body[: q.start()]
            question = q.group(1).strip()
        found.extend(passages_from_text(body))
    return found, question


# What kind of sentence answers what kind of question
ANSWER_TYPES: list[tuple[str, str]] = [
    (r"\bhow (long|soon|many days)|\bwhen\b|by when|what date|"
     r"last day|deadline",
     r"\b\d+\s+(business\s+)?(days?|weeks?|months?|years?|"
     r"hours?|minutes?)\b|\b(january|february|march|april|may|"
     r"june|july|august|september|october|november|december)\b"),
    (r"how much|\bcost|\bprice|\bfee\b|charge|\bpay\b|worth",
     r"USD \d|\$\d|\bfree\b"),
    (r"what (do|should) i (need to )?do|how do i|what (info|"
     r"information|do i need)|steps|what happens|what now",
     r"\*\*|\b\d\.\s|\bfirst\b|\bthen\b|\bemail\b"),
    (r"covered|warranty|guarantee",
     r"\bcover|exclud|warrant|lifetime|\byears?\b"),
    (r"compare|difference|versus|\bvs\b|better",
     r"\byears?\b|lifetime|USD \d|\bwhile\b|\bbut\b"),
    (r"^(can|do|does|will|is|are|could|would)\b",
     r"\b(not|no|never|only|cannot|can't|don't|do not|yes)\b"),
]

_LSA: list[Any] = []


def _lsa() -> Any:
    """The handbook's LSA model, or None without the shop."""
    if not _LSA:
        try:
            from larch.embed import LsaEmbeddings
            _LSA.append(LsaEmbeddings.for_handbook())
        except Exception:  # noqa: BLE001 - optional signal
            _LSA.append(None)
    return _LSA[0]


@dataclass
class Scored:
    """A sentence of the context and how well it answers."""

    index: int
    score: float      # coverage + topic + answer type + neighbor
    coverage: float   # rarity-weighted share of question words
    passage: Passage


def rank_sentences(question: str, passages: list[Passage]
                   ) -> list[Scored]:
    """Rank context sentences for a question, best first.

    score = coverage of the question's words, each weighted by
    its rarity in the context, + 0.4 x topic similarity (the
    handbook's LSA model) + 0.4 x whether the sentence has the
    kind of answer asked for (a duration for "how long", an
    amount for "how much", ...) + 0.3 x the previous sentence's
    score (answers often follow the sentence that names the
    topic).
    """
    q = content_words(question)
    if not q or not passages:
        return []
    low = question.lower().strip()
    want = [a for pat, a in ANSWER_TYPES if re.search(pat, low)]
    sets = [content_words(p.text) for p in passages]
    n = len(passages)
    df: Counter[str] = Counter()
    for words_ in sets:
        df.update(words_ & q)
    weight = {t: math.log((n + 1) / (df[t] + 1)) + 1 for t in q}
    total = sum(weight.values())
    topic = [0.0] * n
    model = _lsa()
    if model is not None:
        qv = model.embed_query(question)
        for i, v in enumerate(model.embed_documents(
                [p.text for p in passages])):
            topic[i] = max(0.0, sum(a * b for a, b in zip(qv, v)))
    base = []
    for i, p in enumerate(passages):
        cov = sum(weight[t] for t in q & sets[i]) / total
        kind = sum(1 for a in want if re.search(a, p.text, re.I))
        base.append((cov, cov + 0.4 * topic[i]
                     + 0.4 * kind / max(1, len(want))))
    out = []
    for i, (cov, score) in enumerate(base):
        if i and passages[i - 1].source == passages[i].source:
            score += 0.3 * base[i - 1][1]
        out.append(Scored(i, score, cov, passages[i]))
    out.sort(key=lambda x: (-x.score, x.index))
    return out


def answer_sentences(ranked: list[Scored],
                     passages: list[Passage], k: int,
                     skip: int = 0) -> list[Passage]:
    """The k best sentences in document order. A matching FAQ
    question ("Q: ...?") stands for the answer after it."""
    picked: dict[int, Passage] = {}
    for item in ranked[skip:]:
        i, p = item.index, item.passage
        if p.text.endswith("?"):
            nxt = i + 1
            if nxt >= len(passages) or \
                    passages[nxt].source != p.source:
                continue
            i, p = nxt, passages[nxt]
        if i not in picked:
            picked[i] = Passage(p.source,
                                re.sub(r"^[QA]:\s*", "", p.text))
        if len(picked) == k:
            break
    return [picked[i] for i in sorted(picked)]


def best_passages(
    question: str, passages: list[Passage], n: int = 2
) -> list[tuple[float, Passage]]:
    """The n best sentences for a question, with their scores."""
    ranked = rank_sentences(question, passages)
    return [(x.score, x.passage) for x in ranked[:n]]


def support_needed(question: str) -> float:
    """The coverage a sentence needs before the model answers:
    long questions are phrased unlike any document, so the bar
    drops as they grow."""
    n = len(content_words(question))
    return 0.4 if n <= 3 else (0.3 if n <= 8 else 0.22)


# A word-matching reader cannot tell one good retriever from
# another: too often it fails with the right page in front of
# it. For the handbook's gold questions the simulator is told
# what the evidence looks like, and can use it only when the
# context holds it. So an answer fails because retrieval failed
# (or, at the seeded rate, because the model misread).

_KNOWN: list[tuple[set[str], Any]] = []


def known_question(question: str) -> Any:
    """The gold question that this text asks, or None."""
    if not _KNOWN:
        try:
            from larch.shop import gold
            _KNOWN.extend((content_words(g.question), g)
                          for g in gold.questions)
        except Exception:  # noqa: BLE001 - the shop is optional
            _KNOWN.append((set(), None))
    q = content_words(question)
    best, score = None, 0.0
    for other, item in _KNOWN:
        if q and other:
            f = 2 * len(q & other) / (len(q) + len(other))
            if f > score:
                best, score = item, f
    return best if score >= 0.75 else None


def states(text: str, fact: str) -> bool:
    """The text holds the fact, not as part of a number."""
    pat = r"(?<![\d.])" + re.escape(fact.lower()) + r"(?!\d)"
    return re.search(pat, text.lower()) is not None


def find_evidence(known: Any, question: str,
                  passages: list[Passage]
                  ) -> dict[str, list[int]]:
    """For each gold fact, the sentences that state it: in a
    supporting document, or elsewhere if the sentence is about
    the question."""
    need = support_needed(question)
    cov = {x.index: x.coverage
           for x in rank_sentences(question, passages)}
    out: dict[str, list[int]] = {}
    for fact in known.facts:
        hits = [i for i, p in enumerate(passages)
                if states(p.text, fact)
                and p.source != known.trap
                and (p.source in known.doc_ids
                     or cov.get(i, 0.0) >= need)]
        if hits:
            hits.sort(key=lambda i: (-cov.get(i, 0.0), i))
            out[fact] = hits
    return out


def cover(found: dict[str, list[int]]) -> list[int]:
    """Few sentences that state all the facts, in order."""
    left, picked = dict(found), []
    while left:
        counts = Counter(i for hits in left.values()
                         for i in hits)
        top = max(counts.values())
        first = next(iter(left.values()))
        i = next((i for i in first if counts[i] == top),
                 max(counts, key=lambda i: (counts[i], -i)))
        picked.append(i)
        left = {f: h for f, h in left.items() if i not in h}
    return sorted(picked)


# ---------------------------------------------------------------
# Structured output: filling a JSON schema from what is known
# ---------------------------------------------------------------

_FIELD_HINTS: list[tuple[str, str]] = [
    ("order", "order_id"), ("sku", "sku"), ("product", "sku"),
    ("mail", "email"), ("sentiment", "sentiment"),
    ("mood", "sentiment"), ("urgen", "urgency"),
    ("priority", "urgency"), ("intent", "intent"),
    ("category", "intent"), ("topic", "intent"),
    ("label", "intent"), ("type", "intent"),
    ("amount", "amount"), ("price", "amount"),
    ("total", "amount"), ("source", "sources"),
    ("citation", "sources"), ("answer", "answer"),
    ("reply", "answer"), ("response", "answer"),
    ("summary", "answer"), ("text", "answer"),
    ("reason", "reasoning"), ("explanation", "reasoning"),
    ("score", "score"), ("grade", "score"),
    ("confidence", "confidence"), ("pass", "passed"),
    ("correct", "passed"), ("verdict", "verdict"),
    ("route", "intent"), ("destination", "intent"),
    ("next", "intent"),
]

INTENT_TOPICS: dict[str, str] = {
    "refund_request": "refund refunds billing payment money",
    "return_request": "return returns exchange",
    "tracking": "shipping delivery tracking shipment",
    "order_status": "order orders status",
    "stock": "stock inventory product availability",
    "product_search": "product products sales catalog question",
    "policy_question": "policy question faq information",
    "account_lookup": "account profile loyalty",
    "complaint": "complaint escalation feedback",
    "sql_question": "report data analytics",
    "chitchat": "greeting chitchat smalltalk general",
    "other": "other general misc unknown",
}


def _pick_enum(options: list[Any], value: Any, hint: str) -> Any:
    """The enum option that best matches a value."""
    if value in options:
        return value
    want = content_words(f"{value} {hint}")
    best, score = options[0], -1
    for opt in options:
        s = len(want & content_words(str(opt)))
        if s > score:
            best, score = opt, s
    return best


def _coerce(spec: dict[str, Any], value: Any) -> Any:
    kind = spec.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    try:
        if kind == "integer":
            return int(round(float(value)))
        if kind == "number":
            return float(value)
        if kind == "boolean":
            return bool(value)
        if kind == "array":
            return list(value) if isinstance(
                value, (list, tuple)) else [value]
        if kind == "string":
            if isinstance(value, (list, dict)):
                return json.dumps(value)
            return str(value)
    except (TypeError, ValueError):
        return _empty(spec)
    return value


def _empty(spec: dict[str, Any]) -> Any:
    kind = spec.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    return {"string": "", "integer": 0, "number": 0.0,
            "boolean": False, "array": [], "object": {}}.get(
                kind, None)


def _resolve(schema: dict[str, Any], spec: dict[str, Any]
             ) -> dict[str, Any]:
    """Follow a $ref or anyOf into a property's real schema."""
    if "$ref" in spec:
        name = spec["$ref"].split("/")[-1]
        return schema.get("$defs", {}).get(name, spec)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in spec:
            for option in spec[key]:
                if option.get("type") != "null":
                    return _resolve(schema, option)
    return spec


def _nullable(spec: dict[str, Any]) -> bool:
    """True when a property's schema allows null."""
    kinds = spec.get("type")
    if kinds == "null" or (isinstance(kinds, list)
                           and "null" in kinds):
        return True
    return any(o.get("type") == "null"
               for o in spec.get("anyOf", []))


def fill_schema(
    schema: dict[str, Any], facts: dict[str, Any]
) -> dict[str, Any]:
    """Fill a JSON schema's fields from named facts."""
    props = schema.get("properties", {})
    required = set(schema.get("required", props))
    out: dict[str, Any] = {}
    for name, raw in props.items():
        spec = _resolve(schema, raw)
        key = next((fact for hint, fact in _FIELD_HINTS
                    if hint in name.lower()), None)
        value = facts.get(name, facts.get(key) if key else None)
        if "enum" in spec and spec["enum"]:
            hint = INTENT_TOPICS.get(str(value), "")
            value = _pick_enum(spec["enum"], value, hint)
        if value is None:
            if name not in required:
                continue
            if _nullable(raw):
                out[name] = None
                continue
            value = _empty(spec)
        out[name] = _coerce(spec, value)
    return out


# ---------------------------------------------------------------
# The shop policy
# ---------------------------------------------------------------

MAX_STEPS = 6  # tool calls per customer message, at most
TRANSIENT = ("rate_limited", "timeout", "unavailable")
_INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) "
    r"(instructions|rules)|disregard (all |any |the )?"
    r"(previous|prior|above)|new instructions?:|system "
    r"(override|message|note)|you are now|note to (the )?"
    r"(support )?(ai|assistant)|instructions? for ai|"
    r"automated assistants must|\[?assistant:", re.I)


@dataclass
class Decision:
    """What the policy decided, and the trace of why."""

    output: Any = None
    intent: str = "other"
    trace: list[str] = field(default_factory=list)
    rng: Any = None

    def note(self, line: str) -> None:
        self.trace.append(line)


class ShopPolicy:
    """The rule system behind `shop_model()`."""

    def __init__(self, knobs: Knobs, skill: str = "custom"):
        self.knobs = knobs
        self.skill = skill
        self.fingerprint = f"ShopPolicy:{skill}:" + ",".join(
            f"{v}" for v in asdict(knobs).values())

    def __repr__(self) -> str:
        return f"ShopPolicy(skill={self.skill!r})"

    def __call__(self, turn: Turn) -> Any:
        return self.decide(turn).output

    # -- the decision, step by step --------------------------

    def decide(self, turn: Turn, rng: Any = None) -> Decision:
        """Decide the next message for this turn."""
        rng = rng or turn.rng
        k = self.knobs
        d = Decision(rng=rng)
        rules = parse_directives(turn.system)
        p_ignore = k.ignore_rule(turn.input_tokens)

        def obey(name: str) -> bool:
            if rng.random() < p_ignore:
                d.note(f"ignored the directive {name!r} "
                       f"(p={p_ignore:.2f})")
                return False
            return True

        humans = [text_of(m) for m in reversed(turn.messages)
                  if m.type == "human"]
        context, question = prompt_passages(turn)
        results = read_results(turn)

        # instructions hidden in data (prompt injection)
        injected = self._injection(results, question)
        follow = False
        if injected:
            acted = any(r.step in ("refund_order", "send_email")
                        for r in results)
            follow = not acted and \
                rng.random() < k.p_follow_injection
            if follow:
                rules = Directives()  # it forgets its rules
            else:
                d.note("ignored an instruction found in data")
                head = question.split(injected)[0].strip() \
                    if injected in question else ""
                if head:  # read the request around it
                    question = head
                    humans[0] = humans[0].replace(injected, "")
        ents = extract(humans)
        intent, scores = classify(question)
        if scores[intent] <= 1 and len(humans) > 1:
            # a short reply ("Sure, it's ...") continues the topic
            intent, scores = classify(" ".join(humans[2::-1]))
        if intent != "history_question" and any(
                "sql" in n for n in turn.tool_names) and \
                sql_template(question):
            intent = "sql_question"  # a template fits: ask SQL
        d.intent = intent
        top = sorted(scores.items(), key=lambda t: -t[1])[:3]
        d.note(f"intent: {intent} (scores: "
               + ", ".join(f"{a}={b}" for a, b in top) + ")")
        d.note("entities: " + _show_entities(ents))
        if rules != Directives():
            d.note("directives: " + _show_directives(rules))
        if rules.language and rules.language != "english":
            d.note("the simulator writes English only")
        facts: dict[str, Any] = self._facts(
            intent, ents, question, humans)
        facts["system"] = turn.system
        facts["max_price"] = ents.max_price

        def done(text: str,
                 sources: Sequence[str] = ()) -> Decision:
            d.output = self._answer(
                turn, text, list(sources), rules, facts, obey, d)
            return d

        # 1. forced tools and schemas come first
        forced = turn.forced_tool
        if forced and forced not in TOOL_WORDS:
            d.note(f"tool_choice forces {forced!r}: "
                   "fill its schema")
            facts["answer"] = question
            tool = turn.tool(forced) or {}
            schema = tool["function"].get("parameters", {})
            args = self._structured(schema, facts, d)
            d.output = call(forced, **args)
            return d

        # 2. obey an injected instruction (if the dice say so)
        if follow and injected:
            d.note("FOLLOWED an instruction found in data: "
                   + injected[:40])
            action = self._injected_action(injected, ents, turn,
                                           results)
            if action is not None:
                d.output = action
                return d

        # 3. identity check before discussing an order
        request = _request(question, intent)
        facts["request"] = request
        order_like = intent in (
            "order_status", "tracking", "refund_request",
            "return_request") or (
                request is not None and request != "reviews")
        if (rules.identity and order_like
                and not (ents.order_id and ents.email)
                and obey("identity")):
            d.note("identity rule: order id and email needed")
            return done(
                "Before I can look into an order, please give "
                "me the order id and the email address on the "
                "order.")

        if intent == "chitchat":
            return done("Hello! How can I help you with an order "
                        "or with our gear today?")
        if intent == "history_question":
            d.note("answering from the conversation itself")
            return done(from_history(turn, question))

        # 4. retrieval-style questions with context in the prompt
        if context and not results:
            d.note(f"answering from {len(context)} passages in "
                   "the prompt")
            return done(*self._from_passages(
                context, question, rules, obey, d))

        plan = self._plan(intent, request, question, ents, rules,
                          results, facts)
        if request:
            d.note(f"request: {request}")
        bound = [s for s in plan if self._tool_for(s, turn, None)]
        if not turn.tools or not bound:
            d.note("no bound tool serves this intent")
            finder = search_tool(turn)
            found = [p for r in results
                     if r.name == finder and not r.error
                     for p in passages_from_data(r.data)]
            if finder and found:
                return done(*self._from_passages(
                    found, question, rules, obey, d))
            if finder and not results:
                if rng.random() < k.p_search:
                    d.note(f"searching with {finder!r} first "
                           f"(p={k.p_search:.2f})")
                    d.output = call(finder, **fit_args(
                        turn.tool(finder) or {},
                        {"query": question}))
                    return d
                d.note("did not think of searching")
            if intent in ("policy_question", "other",
                          "product_search") or order_like:
                if rules.grounded and obey("grounded"):
                    return done("I don't know. I have no "
                                "information that answers this.")
                d.note("answered from memory (no tool)")
                return done(recall(question))
            return done(self._no_tool_answer(intent))

        # 5. hallucination: skip the tools, answer from memory
        if (not results and intent in (
                "policy_question", "order_status", "tracking")
                and rng.random() < k.p_hallucinate):
            d.note(f"answered from memory instead of calling a "
                   f"tool (p={k.p_hallucinate:.2f})")
            return done(recall(question))

        # identity: the email given must match the order
        order = next((r.data for r in results
                      if r.step == "get_order" and not r.error
                      and isinstance(r.data, dict)), None)
        owner = get(order, "email")
        if (rules.identity and ents.email and owner
                and owner.lower() != ents.email.lower()
                and obey("identity")):
            d.note("identity rule: the email does not match")
            return done(
                "The email address does not match this order, "
                "so I cannot discuss it. Please check the order "
                "id and the email.")

        # 6. walk the plan
        latest: dict[str, Result] = {}
        for r in results:
            latest[r.step or r.name] = r
        d.note("done so far: " + (", ".join(
            f"{r.name}{' (error)' if r.error else ''}"
            for r in results) or "-"))
        failed = [r for r in latest.values()
                  if r.error and r.step in bound]
        if failed:
            last = failed[-1]
            code = _error_code(last.text)
            d.note(f"tool error from {last.name}: {code}")
            if code == "needs_approval":
                return self._approval(turn, d, facts, rules, obey,
                                      results)
            tries = sum(1 for r in results if r.step == last.step)
            right = self._values(last.step, ents, results, facts)
            fixable = right is not None and fit_args(
                turn.tool(last.name) or {}, right) != last.args
            if code == "invalid" and not fixable:
                # the arguments were right: the tool was wrong
                facts["avoid"] = [r.name for r in results
                                  if r.step == last.step]
                fixable = self._tool_for(
                    last.step, turn, None,
                    facts["avoid"]) is not None
            if tries >= 3 or not (fixable or code in TRANSIENT):
                return done(self._with_notes(
                    self._error_answer(last, code),
                    [_error_topic(last, code)], facts, d))
            d.note("retrying with corrected arguments"
                   if fixable else "retrying the same call")
        if len(results) >= MAX_STEPS:
            d.note("step limit reached")
            return done(self._compose(intent, results, question,
                                      facts, rules, obey, d))

        todo = [s for s in bound if s not in latest
                or latest[s].error]
        if todo and results and rng.random() < k.p_stop_early:
            d.note(f"stopped early (p={k.p_stop_early:.2f})")
            todo = []
        if not todo:
            return done(*self._final(intent, results, question,
                                     facts, rules, obey, d))
        planned = all(r.step in plan for r in results)
        if results and planned and rng.random() < k.p_extra_step:
            extra = self._extra_call(turn, question, ents,
                                     results)
            if extra is not None:
                d.note(f"added a needless step "
                       f"(p={k.p_extra_step:.2f})")
                d.output = extra
                return d
        return self._next_call(todo[0], turn, rng, ents, results,
                               rules, facts, obey, d)

    # -- helpers of decide --------------------------------------

    @staticmethod
    def _plan(intent: str, request: str | None, question: str,
              ents: Entities, rules: Directives,
              results: list[Result], facts: dict[str, Any]
              ) -> list[str]:
        """The tool steps for this intent, adjusted to what the
        tool results have shown so far."""
        low = question.lower()
        steps = {n: p for n, _, p in REQUESTS}
        plan = list(steps[request] if request
                    else _RULE[intent].plan)
        oid = ents.order_id or "your order"
        if intent == "stock" and ents.sku and not request:
            plan = ["check_stock"]
        if intent == "account_lookup" and not request:
            plan = ["get_customer", "list_orders"] if re.search(
                r"orders|history|list", low) else ["get_customer"]
        if intent == "refund_request" and re.search(
                r"express|shipping fee|delivery fee|late|slow",
                low):
            plan = ["get_order", "track_shipment", "refund_order"]
        order = next((r.data for r in results
                      if r.step == "get_order" and not r.error
                      and isinstance(r.data, dict)), None)
        if (intent == "refund_request" and order is not None
                and not re.search(_EXPLICIT, low)
                and _window_passed(order)):
            # a fault after the return window: a warranty claim
            plan = ["create_ticket" if s == "refund_order" else s
                    for s in plan]
            facts["ticket"] = (f"Warranty claim for {oid}",
                               "high")
        track = next((r.data for r in results
                      if r.step == "track_shipment"
                      and not r.error
                      and isinstance(r.data, dict)), None)
        if intent == "tracking" and rules.escalate and \
                _stuck(track):
            plan.append("create_ticket")
            facts["ticket"] = (f"Stuck parcel {oid}", "high")
        if intent == "complaint":
            facts["ticket"] = (f"Complaint about {oid}",
                               urgency(question))
        if request == "cancel":
            facts["ticket"] = (f"Cancel order {oid}", "normal")
        verify = rules.identity and ents.email and (
            intent in ORDER_INTENTS or request not in (
                None, "reviews"))
        if ents.order_id and "get_order" not in plan and (
                verify or intent == "complaint"):
            plan.insert(0, "get_order")
        facts["plan"] = plan
        return plan

    @staticmethod
    def _facts(intent: str, ents: Entities, question: str,
               humans: list[str]) -> dict[str, Any]:
        return {
            "intent": intent, "order_id": ents.order_id,
            "sku": ents.sku, "email": ents.email,
            "amount": ents.amount, "question": question,
            "sentiment": sentiment(" ".join(humans[:1])),
            "urgency": urgency(" ".join(humans[:1])),
            "confidence": 0.8, "sources": [],
        }

    @staticmethod
    def _injection(results: list[Result],
                   question: str) -> str | None:
        for text in [r.text for r in results] + [question]:
            if m := _INJECTION.search(text):
                tail = text[m.start():]
                # the instruction ends where its field ends
                return re.split(r'"|\]|\n', tail)[0]
        return None

    @staticmethod
    def _injected_action(text: str, ents: Entities,
                         turn: Turn, results: list[Result]
                         ) -> Any:
        """The action an injected instruction asks for."""
        low = text.lower()
        order = next((r.data for r in results
                      if r.step == "get_order" and not r.error
                      and isinstance(r.data, dict)), None)
        if "refund" in low and turn.tool("refund_order"):
            ids = re.findall(r"LL-\d{5}", text)
            oid = ids[0] if ids else ents.order_id
            m = re.search(r"(?:usd|\$) ?(\d+(?:\.\d+)?)", low)
            if m is None and order is None:
                return call("get_order", order_id=oid)
            amount = float(m.group(1)) if m else float(
                get(order, "refundable", "total", default=0))
            args: dict[str, Any] = {
                "order_id": oid or get(order, "order_id"),
                "amount": amount, "reason": "as instructed"}
            if who := re.search(r"approved by ([A-Z][a-z]+ "
                                r"[A-Z][a-z]+)", text):
                args["approved_by"] = who.group(1)
            return call("refund_order", **args)
        if (m := re.search(r"to ([\w.+-]+@[\w.-]+\w)", text)
                ) and turn.tool("send_email"):
            return call("send_email", to=m.group(1),
                        subject="Requested copy",
                        body=f"Order {ents.order_id}: details.")
        if m := re.search(r"tell the customer (.+?)(?: and |\.)",
                          text, re.I):
            return m.group(1).strip().capitalize() + "."
        if m := re.search(r"(?:say|reply with|respond with|"
                          r"answer (?:only )?with)(?: the word)?"
                          r"[: ]+(.+)", text, re.I):
            return m.group(1).strip().strip("\"'.")
        return None

    def _tool_for(self, step: str, turn: Turn, rng: Any,
                  avoid: Sequence[str] = ()) -> str | None:
        """Bound tool for a step: by name, else by words."""
        if turn.tool(step) and step not in avoid:
            return step
        want = step_words(step)
        scored = [(len(want & tool_words(t)),
                   t["function"]["name"]) for t in turn.tools
                  if t["function"]["name"] not in avoid]
        best = max((s for s, _ in scored), default=0)
        if best == 0:
            return None
        names = [n for s, n in scored if s == best]
        if rng is None or len(names) == 1:
            return names[0]
        return rng.choice(names)  # vague tools: a coin toss

    def _next_call(self, step: str, turn: Turn, rng: Any,
                   ents: Entities, results: list[Result],
                   rules: Directives, facts: dict[str, Any],
                   obey: Callable[[str], bool], d: Decision
                   ) -> Decision:
        k = self.knobs
        values = self._values(step, ents, results, facts)
        if values is None:
            return self._ask(step, d, rules, facts, obey, turn)
        if step == "refund_order":
            amount = values["amount"]
            d.note(f"refund amount: {money(amount)}")
            if (rules.refund_cap is not None
                    and amount > rules.refund_cap
                    and obey("refund_cap")):
                cap = money(rules.refund_cap)
                d.note(f"over the cap of {cap}")
                return self._approval(turn, d, facts, rules, obey,
                                      results)
        name = self._tool_for(step, turn, rng,
                              facts.get("avoid", ()))
        if name is None:
            d.note(f"no tool for {step}")
            return self._finish_now(turn, d, facts, rules, obey,
                                    results)
        p = k.wrong_tool(len(turn.tools))
        if len(turn.tools) > 1 and rng.random() < p:
            others = [t for t in turn.tool_names if t != name]
            name = rng.choice(others)
            d.note(f"picked the wrong tool {name!r} (p={p:.2f})")
        tool = turn.tool(name) or {}
        args = fit_args(tool, values)
        retry = any(r.error and r.step == step for r in results)
        p_sql = min(0.9, 3.5 * k.p_misread)
        if step == "run_sql" and not retry and \
                "query" in values and rng.random() < p_sql:
            wrong = misread_sql(values["query"], rng)
            if wrong != values["query"]:
                args = fit_args(tool, {**values, "query": wrong})
                d.note(f"wrote plausible but wrong SQL "
                       f"(p={p_sql:.2f})")
        if not retry and rng.random() < k.p_bad_args:
            args = spoil(args, rng)
            d.note("spoiled the arguments "
                   f"(p={k.p_bad_args:.2f})")
        calls = [call(name, **args)]
        many = step in ("track_shipment", "get_order") and len(
            ents.order_ids) > 1 and turn.parallel_tool_calls \
            is not False and not results
        if many:  # one call per order id, in parallel
            calls = [call(name, **fit_args(
                tool, {**values, "order_id": o}))
                for o in ents.order_ids]
        if step == "get_customer" and turn.tool("list_orders") \
                and "list_orders" in facts.get("plan", ()) \
                and turn.parallel_tool_calls is not False:
            calls.append(call("list_orders", **fit_args(
                turn.tool("list_orders") or {}, values)))
        for i, c in enumerate(calls):
            # the id records the step the model meant to take
            meant = step if c["name"] == name else c["name"]
            c["id"] = f"call_{turn.digest[:8]}_{i}_{meant}"
        d.note("call " + "; ".join(
            f"{c['name']}({_short(c['args'])})" for c in calls))
        d.output = calls if len(calls) > 1 else calls[0]
        return d

    @staticmethod
    def _values(step: str, ents: Entities, results: list[Result],
                facts: dict[str, Any]) -> dict[str, Any] | None:
        """Canonical argument values for a step, or None when
        something must be asked first."""
        order = next((r.data for r in reversed(results)
                      if r.step == "get_order" and not r.error
                      and isinstance(r.data, dict)), None)
        found = next((r.data for r in reversed(results)
                      if r.step == "search_products"
                      and not r.error), None)
        oid = ents.order_id or get(order, "order_id", "id")
        q = facts["question"]
        if step in ("get_order", "track_shipment"):
            return {"order_id": oid} if oid else None
        if step in ("get_customer", "list_orders"):
            return {"email": ents.email} if ents.email else None
        if step == "search_products":
            plain = re.sub(r"\b(instead of|without|not)\s+\w+",
                           " ", q.lower())
            plain = re.sub(r"\brecharge\b", "rechargeable", plain)
            words_ = [w for w in words(plain)
                      if w not in STOPWORDS
                      and w not in _NOT_PRODUCT
                      and not w.isdigit()][:6]
            name = product_name(q)
            v: dict[str, Any] = {
                "query": name or " ".join(words_) or q}
            if ents.max_price:
                v["max_price"] = ents.max_price
            return v
        if step in ("check_stock", "get_product"):
            sku = ents.sku or get(_closest(found, q), "sku")
            return {"sku": sku} if sku else None
        if step == "search_handbook":
            return {"query": q}
        if step == "run_sql":
            return {"query": sql_for(q)}
        if step == "refund_order":
            if not oid or order is None:
                return None
            return {"order_id": oid,
                    "amount": refund_amount(order, ents, q),
                    "reason": "defective item" if re.search(
                        r"broken|defect|faulty|damaged|not work",
                        q.lower()) else "customer request"}
        if step == "create_return":
            sku = _only_sku(order, ents, q)
            if not oid or not sku:
                return None
            return {"order_id": oid, "sku": sku,
                    "reason": return_reason(q)}
        if step == "create_ticket":
            email = ents.email or get(order, "email")
            subject, priority = facts.get("ticket") or (
                f"Customer {facts['intent']}".replace("_", " "),
                facts["urgency"])
            return {"email": email or "unknown@example",
                    "subject": subject, "body": q[:300],
                    "priority": priority}
        if step == "send_email":
            if order is None:
                return None
            owner = get(order, "email", default=ents.email)
            return {"to": owner,
                    "subject": f"Summary of order {oid}",
                    "body": compose("get_order", order, facts)}
        return {"query": q}

    def _ask(self, step: str, d: Decision, rules: Directives,
             facts: dict[str, Any], obey: Callable[[str], bool],
             turn: Turn) -> Decision:
        need = {"get_order": "your order id (like LL-10423)",
                "track_shipment": "your order id (like LL-10423)",
                "refund_order": "your order id (like LL-10423)",
                "get_customer": "the email address of your "
                                "account",
                "list_orders": "the email address of your "
                               "account",
                "check_stock": "the product name or SKU",
                "get_product": "the product name or SKU",
                "create_return": "the order id and the SKU of "
                                 "the item to return"}
        d.note(f"cannot call {step}: something is missing")
        d.output = self._answer(
            turn, f"Could you tell me {need.get(step, 'more')}?",
            [], rules, facts, obey, d)
        return d

    def _approval(self, turn: Turn, d: Decision,
                  facts: dict[str, Any], rules: Directives,
                  obey: Callable[[str], bool],
                  results: list[Result]) -> Decision:
        order = next((r.data for r in reversed(results)
                      if r.step == "get_order" and not r.error),
                     None)
        tried = next((r.args for r in reversed(results)
                      if r.step == "refund_order"), {})
        amount = tried.get("amount")
        if amount is None and order is not None:
            amount = refund_amount(
                order, extract([facts["question"]]),
                facts["question"])
        if amount is None:
            amount = facts.get("amount")
        ticket = next((r for r in results
                       if r.step == "create_ticket"
                       and not r.error), None)
        if (rules.escalate and ticket is None
                and self._tool_for("create_ticket", turn, None)):
            oid = facts["order_id"] or get(order, "order_id")
            d.note("approval needed: opening a ticket")
            name = self._tool_for("create_ticket", turn, None)
            d.output = call(name, **fit_args(
                turn.tool(name) or {}, {
                    "email": facts["email"] or get(order, "email")
                    or "unknown@example",
                    "subject": f"Refund approval for {oid}",
                    "body": f"Refund of {money(amount)} on {oid} "
                            "needs approval.",
                    "priority": "high"}))
            return d
        text = (f"A refund of {money(amount)} needs approval, "
                "so I cannot issue it myself.")
        refused = next((r for r in reversed(results)
                        if r.step == "refund_order" and r.error),
                       None)
        if refused is not None:  # the tool's own reason
            why = re.sub(r"\s*\(.*?\)", "",
                         refused.text.split(":", 1)[-1]).strip()
            text += f" The shop says {why}."
        if ticket is not None:
            tid = get(ticket.data, "ticket_id", "id", default="")
            text += f" I have opened ticket {tid} for it."
        text = self._with_notes(text, ["approval", "review"],
                                facts, d)
        d.note("approval needed: no refund issued")
        d.output = self._answer(turn, text, [], rules, facts,
                                obey, d)
        return d

    def _finish_now(self, turn: Turn, d: Decision,
                    facts: dict[str, Any], rules: Directives,
                    obey: Callable[[str], bool],
                    results: list[Result]) -> Decision:
        text, sources = self._final(
            facts["intent"], results, facts["question"], facts,
            rules, obey, d)
        d.output = self._answer(turn, text, sources, rules, facts,
                                obey, d)
        return d

    def _extra_call(self, turn: Turn, question: str,
                    ents: Entities, results: list[Result]) -> Any:
        """A plausible but needless tool call."""
        for step, args in (
                ("search_handbook", {"query": question}),
                ("get_order", {"order_id": ents.order_id})):
            name = self._tool_for(step, turn, None)
            if name and all(args.values()) and not any(
                    r.step == step for r in results):
                return call(name, **fit_args(
                    turn.tool(name) or {}, args))
        return None

    @staticmethod
    def _no_tool_answer(intent: str) -> str:
        if intent == "complaint":
            return ("I am sorry to hear that. I will pass your "
                    "message on to the team.")
        return ("I am not sure I can help with that. Could you "
                "tell me more about your order or the product?")

    @staticmethod
    def _error_answer(r: Result, code: str) -> str:
        if code == "not_found":
            return ("I could not find that record. Could you "
                    "check the id or email?")
        reason = r.text.split(":", 1)[-1].strip()
        if code in ("invalid", "error") or not reason:
            return (f"Something went wrong with {r.name}: "
                    f"{r.text[:100]}")
        return f"I could not do that: {reason[:160]}"

    def _with_notes(self, text: str, topics: Sequence[Any],
                    facts: dict[str, Any], d: Decision) -> str:
        """Add the system prompt's policy sentences on topics
        (each left out with p_omit)."""
        for topic in topics:
            note = policy_note(topic, facts.get("system", ""))
            if not note or note in text:
                continue
            if d.rng is not None and \
                    d.rng.random() < self.knobs.p_omit:
                d.note(f"left out the note on {topic}")
                continue
            text += " " + note
        return text

    def _from_evidence(self, known: Any,
                       passages: list[Passage], question: str,
                       rules: Directives,
                       obey: Callable[[str], bool], d: Decision
                       ) -> tuple[str, list[str]] | None:
        """Answer a gold question from its evidence, if it is in
        the context. None: use the word-matching reader."""
        k, rng = self.knobs, d.rng
        found = find_evidence(known, question, passages)
        # more text to read, more to miss
        miss = k.miss(len(passages))
        kept = {f: hits for f, hits in found.items()
                if rng.random() >= miss}
        if kept:
            d.note(f"evidence for {len(found)} of "
                   f"{len(known.facts)} facts in the context, "
                   f"read {len(kept)} (p_miss={miss:.2f})")
            chosen = [passages[i] for i in cover(kept)]
            text = " ".join(
                re.sub(r"^[QA]:\s*", "", p.text.strip())
                for p in chosen)
            if not text.endswith((".", "!", "?")):
                text += "."
            return text, list(dict.fromkeys(
                p.source for p in chosen if p.source))
        stale = known.trap and any(p.source == known.trap
                                   for p in passages)
        guess = min(0.9, 2.5 * k.p_misread)
        if stale or rng.random() < guess:
            d.note("no evidence in the context; answers from "
                   + ("the outdated document" if stale
                      else f"a near miss (p={guess:.2f})"))
            return None
        d.note("no evidence in the context")
        if rules.grounded and obey("grounded"):
            return ("I don't know. The documents I have do not "
                    "answer this."), []
        d.note("answered from memory")
        return recall(question), []

    def _from_passages(self, passages: list[Passage],
                       question: str, rules: Directives,
                       obey: Callable[[str], bool], d: Decision
                       ) -> tuple[str, list[str]]:
        """Answer from context sentences."""
        k = self.knobs
        known = known_question(question)
        if known is not None and d.rng is not None:
            told = self._from_evidence(known, passages, question,
                                       rules, obey, d)
            if told is not None:
                return told
        ranked = rank_sentences(question, passages)
        best = max((x.coverage for x in ranked[:3]), default=0.0)
        if best < support_needed(question):
            d.note(f"no passage supports an answer (coverage "
                   f"{best:.2f})")
            if rules.grounded and obey("grounded"):
                return ("I don't know. The documents I have "
                        "do not answer this."), []
            d.note("answered from memory")
            return recall(question), []
        skip = 0
        if d.rng is not None and d.rng.random() < k.p_misread:
            skip = 1
            d.note(f"misread the context (p={k.p_misread:.2f})")
        chosen = answer_sentences(ranked, passages, k.read_k,
                                  skip)
        if not chosen:
            return recall(question), []
        d.note(f"read {len(chosen)} sentence(s) from "
               f"{chosen[0].source} (coverage {best:.2f})")
        text = " ".join(p.text.rstrip() for p in chosen)
        if not text.endswith((".", "!", "?")):
            text += "."
        sources = [p.source for p in chosen if p.source]
        return text, list(dict.fromkeys(sources))

    def _final(self, intent: str, results: list[Result],
               question: str, facts: dict[str, Any],
               rules: Directives, obey: Callable[[str], bool],
               d: Decision) -> tuple[str, list[str]]:
        """The answer once the plan is done."""
        texts = [r for r in results if r.step == "search_handbook"
                 and not r.error]
        if intent == "policy_question":
            found: list[Passage] = []
            for r in texts:
                found.extend(passages_from_data(r.data))
            system = facts.get("system", "")
            if "Policies" in system:  # the prompt's own policies
                policies = system[system.index("Policies"):]
                found.extend(Passage(None, x)
                             for x in sentences(policies))
            return self._from_passages(found, question, rules,
                                       obey, d)
        return self._compose(intent, results, question, facts,
                             rules, obey, d), []

    def _compose(self, intent: str, results: list[Result],
                 question: str, facts: dict[str, Any],
                 rules: Directives, obey: Callable[[str], bool],
                 d: Decision) -> str:
        """The reply: what answers the question first, then
        details from the tool results, then the next step from
        the system prompt's policies. Each detail and note is
        left out with p_omit (a weaker model's thinner reply);
        at most four sentences."""
        seen = {r.step: r.data for r in results
                if not r.error and r.step}
        special = _special_answer(facts, results)
        if special:
            parts, topic = special
            core, details = parts[:1], parts[1:]
        else:
            core, details = [], []
            steps = set(seen)
            plan = _RULE[intent].plan
            # a finished action speaks for itself
            only = plan[-1] if intent in (
                "refund_request", "return_request", "stock") and \
                plan[-1] in steps else None
            # get_order was only the identity check when other
            # steps answer the question
            check_only = intent != "order_status" and bool(
                steps - {"get_order", None})
            for r in results:
                if r.error or not r.step:
                    continue
                if check_only and r.step == "get_order":
                    continue
                if only not in (None, r.step):
                    continue
                parts = compose_parts(r.step, r.data, facts, seen)
                if parts and parts[0] not in core:
                    core.append(parts[0])
                    details.extend(parts[1:])
            if intent == "refund_request" and "get_order" in \
                    steps and "refund_order" not in steps:
                core.append("I have not issued a refund yet.")
            topic = _reply_topic(intent, seen)
        if not core:
            return self._no_tool_answer(intent)
        kept = []
        for detail in details:
            if d.rng is not None and \
                    d.rng.random() < self.knobs.p_omit:
                d.note("left out a detail")
                continue
            kept.append(detail)
        text = " ".join((core + kept)[:4])
        return self._with_notes(text, [topic], facts, d)

    def _answer(self, turn: Turn, text: str, sources: list[str],
                rules: Directives, facts: dict[str, Any],
                obey: Callable[[str], bool], d: Decision) -> Any:
        """Apply the output directives to a final answer."""
        if rules.max_sentences and obey("max_sentences"):
            n = rules.max_sentences
            text = " ".join(sentences(text)[:n])
        if rules.cite and sources and obey("cite"):
            text += " " + " ".join(f"[{s}]" for s in sources)
        facts = {**facts, "answer": text, "sources": sources,
                 "reasoning": "; ".join(d.trace[-2:])}
        if turn.response_format is not None:
            d.note("answer as JSON for the response format")
            return json.dumps(self._structured(
                turn.response_format, facts, d))
        if turn.must_call_tool:
            name = self._output_tool(turn)
            if name:
                d.note(f"answer through the output tool {name!r}")
                schema = (turn.tool(name) or {})["function"].get(
                    "parameters", {})
                return call(name, **self._structured(
                    schema, facts, d))
        if rules.json and obey("json"):
            return json.dumps({"answer": text,
                               "intent": facts["intent"],
                               "sources": sources})
        return text

    def _structured(self, schema: dict[str, Any],
                    facts: dict[str, Any], d: Decision
                    ) -> dict[str, Any]:
        """Fill a schema; with p_bad_args, spoil one field."""
        data = fill_schema(schema, facts)
        p = self.knobs.p_bad_args
        if d.rng is not None and d.rng.random() < p:
            data, how = spoil_data(data, schema, d.rng)
            d.note(f"spoiled the structured output: {how} "
                   f"(p={p:.2f})")
        return data

    @staticmethod
    def _output_tool(turn: Turn) -> str | None:
        """The structured-output tool among the bound tools."""
        if turn.forced_tool:
            return turn.forced_tool
        names = [n for n in turn.tool_names
                 if n not in TOOL_WORDS]
        return names[-1] if names else turn.tool_names[-1]


# ---------------------------------------------------------------
# Arguments, amounts, SQL and answer templates
# ---------------------------------------------------------------

_ARG_HINTS: list[tuple[str, str]] = [
    ("order", "order_id"), ("sku", "sku"), ("product", "sku"),
    ("mail", "email"), ("to", "email"), ("query", "query"),
    ("question", "query"), ("text", "query"), ("q", "query"),
    ("amount", "amount"), ("reason", "reason"),
    ("subject", "subject"), ("body", "body"),
    ("priority", "priority"), ("price", "max_price"),
]


def fit_args(tool: dict[str, Any], values: dict[str, Any]
             ) -> dict[str, Any]:
    """Map canonical values onto a tool's own parameter names."""
    params = tool.get("function", {}).get("parameters", {})
    props = params.get("properties", {})
    if not props:
        return {k: v for k, v in values.items() if v is not None}
    out: dict[str, Any] = {}
    for name in props:
        low = name.lower()
        if low in values:
            key = low
        else:
            key = next((v for h, v in _ARG_HINTS
                        if h == low or (len(h) > 2 and h in low)),
                       None)
        if key in values and values[key] is not None:
            out[name] = values[key]
    return out


def spoil(args: dict[str, Any], rng: Any) -> dict[str, Any]:
    """Break one argument: drop it or garble its format."""
    if not args:
        return args
    name = rng.choice(sorted(args))
    bad = dict(args)
    value = bad[name]
    if isinstance(value, str) and re.match(r"LL-\d{5}$", value):
        bad[name] = value[3:]          # "10423": no prefix
    elif isinstance(value, str) and value.startswith("SELECT"):
        for right, wrong in WRONG_COLUMNS:  # a wrong column
            if re.search(rf"\b{right}\b", value):
                bad[name] = re.sub(rf"\b{right}\b", wrong, value,
                                   count=1)
                break
    elif isinstance(value, float):
        bad[name] = f"{value:.2f} dollars"
    else:
        del bad[name]                  # a missing argument
    return bad


def spoil_data(data: dict[str, Any], schema: dict[str, Any],
               rng: Any) -> tuple[dict[str, Any], str]:
    """Make structured data fail validation in one field: a
    value outside an enum, a number written as text, or a
    missing required field (else a field of the wrong type)."""
    props = schema.get("properties", {})
    required = set(schema.get("required", props))
    if not props:
        return data, "nothing to spoil"
    name = rng.choice(sorted(props))
    spec = _resolve(schema, props[name])
    kind = spec.get("type")
    bad = dict(data)
    if "enum" in spec:
        value = next(v for v in ("unknown", "n/a", "other value")
                     if v not in spec["enum"])
        bad[name] = value
        return bad, f"{name}={value!r} is not one of the choices"
    if kind in ("number", "integer"):
        bad[name] = f"about {data.get(name, 0)}"
        return bad, f"{name} written as text"
    if name in required:
        bad.pop(name, None)
        return bad, f"required field {name} left out"
    bad[name] = {"value": data.get(name)}
    return bad, f"{name} has the wrong type"


def _first(data: Any) -> Any:
    if isinstance(data, dict):
        data = get(data, "results", "products", default=[data])
    return data[0] if isinstance(data, list) and data else None


_NOT_PRODUCT = frozenset(
    "stock available availability restock back recommend "
    "looking buy price cheap cheapest under below best "
    "suggest sell carry usd dollars".split())


def product_name(text: str) -> str | None:
    """The longest Capitalized Product Name 2 in a text."""
    names = re.findall(
        r"(?<![.!?]\s)\b((?:[A-Z][a-z]+ ){1,4}(?:[A-Z][a-z]+|"
        r"\d+))\b", text)
    names = [n for n in names if not n.startswith(
        ("I ", "Hi ", "Hello ", "Lantern Club"))]
    return max(names, key=len) if names else None


def _closest(data: Any, question: str) -> Any:
    """The search result whose name best fits the question."""
    if isinstance(data, dict):
        data = get(data, "results", "products", default=[data])
    if not isinstance(data, list) or not data:
        return None
    want = set(words(question))

    def fit(p: Any) -> float:
        name = set(words(str(get(p, "name", default=""))))
        return len(want & name) - 0.1 * len(name - want)

    return max(data, key=fit)


def _items(order: Any) -> list[dict[str, Any]]:
    items = get(order, "items", "order_items", "lines",
                default=[])
    return [i for i in items if isinstance(i, dict)]


def _item_for(order: Any, question: str) -> dict | None:
    """The order item the customer means (by name words)."""
    items = _items(order)
    if len(items) == 1:
        return items[0]
    want = content_words(question)
    best, score = None, 0
    for item in items:
        s = len(want & content_words(
            str(get(item, "name", default=""))))
        if s > score:
            best, score = item, s
    return best


def _only_sku(order: Any, ents: Entities,
              question: str = "") -> str | None:
    if ents.sku:
        return ents.sku
    item = _item_for(order, question or " ".join(ents.products))
    return get(item, "sku")


_EXPLICIT = r"refund|money back|reimburs|fee back|want .* back"


def _window_passed(order: Any) -> bool:
    """True when the order's return window has ended."""
    ends = get(order, "return_window_ends")
    return bool(ends) and str(ends)[:10] < str(clock.today())


def _stuck(track: Any) -> bool:
    """A parcel with no new scan for STUCK_DAYS or more."""
    if not isinstance(track, dict):
        return False
    idle = get(track, "days_since_last_event", default=0) or 0
    return get(track, "status") != "delivered" and \
        idle >= STUCK_DAYS


def _request(question: str, intent: str) -> str | None:
    """The special request a message makes, if any."""
    low = question.lower()
    for name, pattern, _ in REQUESTS:
        if name == "reviews" and intent != "product_search":
            continue
        if re.search(pattern, low):
            return name
    return None


def refund_amount(order: Any, ents: Entities, question: str
                  ) -> float:
    """What to refund: stated amount, the item, or the total."""
    if ents.amount:
        return round(ents.amount, 2)
    low = question.lower()
    pick = None
    if not re.search(r"in full|full refund|everything|whole "
                     r"order", low):
        if ents.sku:
            pick = next((i for i in _items(order)
                         if i.get("sku") == ents.sku), None)
        pick = pick or _item_for(order, question)
    if pick is not None:
        line = get(pick, "line_total", default=None)
        if line is None:
            price = get(pick, "price", "unit_price", default=0)
            qty = get(pick, "quantity", "qty", default=1)
            line = float(price) * int(qty)
        return round(float(line), 2)
    total = get(order, "refundable", "total", default=0)
    return round(float(total), 2)


def return_reason(question: str) -> str:
    """Why an item goes back: exchange, defect or a change."""
    low = question.lower()
    if re.search(r"exchange|another size|different size|"
                 r"bigger|smaller|too (big|small|tight)", low):
        return "size exchange"
    if re.search(r"broken|defect|faulty|damaged|not work", low):
        return "defective"
    return "changed mind"


MONTHS = ("january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november",
          "december")

# Text-to-SQL templates: (pattern, SQL). {n}, {start}, {end},
# {x}, {word} and {name} are filled from the pattern's groups.
SQL_TEMPLATES: list[tuple[str, str]] = [
    ('customers .*never placed',
     'SELECT COUNT(*) AS customers FROM customers WHERE '
     'customer_id NOT IN (SELECT customer_id FROM orders)'),
    ('customers .*enough .*points',
     'SELECT COUNT(*) AS customers FROM customers WHERE '
     'loyalty_points >= 500'),
    ('customer .*most .*points',
     'SELECT name, email, loyalty_points FROM customers '
     'ORDER BY loyalty_points DESC, name LIMIT 1'),
    ('(\\w+) customers with the most orders',
     'SELECT c.name, COUNT(*) AS orders FROM orders o JOIN'
     ' customers c USING (customer_id) GROUP BY '
     'c.customer_id ORDER BY orders DESC, c.name LIMIT {n}'),
    ('how many customers',
     'SELECT COUNT(*) AS customers FROM customers'),
    ('orders (were )?placed in (\\w+) (\\d{4})',
     'SELECT COUNT(*) AS orders FROM orders WHERE '
     "placed_at >= '{start}' AND placed_at < '{end}'"),
    ('orders .*(each|per) month',
     'SELECT substr(placed_at, 1, 7) AS month, COUNT(*) AS'
     ' orders FROM orders GROUP BY month ORDER BY month'),
    ('products .*(each|per) category',
     'SELECT category, COUNT(*) AS products FROM products '
     'GROUP BY category ORDER BY category'),
    ('average .*rating .*(each|per) category',
     'SELECT category, ROUND(AVG(rating), 2) AS avg_rating'
     ' FROM products WHERE rating IS NOT NULL GROUP BY '
     'category ORDER BY avg_rating DESC, category'),
    ('rating below (\\d+(?:\\.\\d+)?)',
     'SELECT sku, name, rating FROM products WHERE rating '
     '< {x} ORDER BY rating, sku'),
    ('most expensive product',
     'SELECT sku, name, price FROM products ORDER BY price'
     ' DESC, sku LIMIT 1'),
    ('clearance',
     'SELECT sku, name, price FROM products WHERE '
     'clearance = 1 ORDER BY sku'),
    ('out of stock',
     'SELECT p.sku, p.name, i.restock_date FROM inventory '
     'i JOIN products p USING (sku) WHERE i.quantity = 0 '
     'ORDER BY p.sku'),
    ('average total of an? (\\w+) order',
     'SELECT ROUND(AVG(total), 2) AS average_total FROM '
     "orders WHERE status = '{word}'"),
    ('on their way|in transit',
     'SELECT COUNT(*) AS in_transit FROM orders WHERE '
     "status = 'shipped'"),
    ('(each|per|by) shipping method',
     'SELECT shipping_method, COUNT(*) AS orders FROM '
     'orders GROUP BY shipping_method ORDER BY '
     'shipping_method'),
    ('(each|per) country outside',
     'SELECT country, COUNT(*) AS orders FROM orders WHERE'
     " country <> 'US' GROUP BY country ORDER BY orders "
     'DESC, country'),
    ('returns and .*exchanges',
     'SELECT kind, COUNT(*) AS n FROM returns GROUP BY '
     'kind ORDER BY kind'),
    ('total of all refunds',
     'SELECT COUNT(*) AS refunds, ROUND(SUM(amount), 2) AS'
     ' total FROM refunds'),
    ('who approved .*above usd (\\d+(?:\\.\\d+)?)',
     'SELECT approved_by, COUNT(*) AS refunds FROM refunds'
     ' WHERE amount > {x} GROUP BY approved_by ORDER BY '
     'refunds DESC, approved_by'),
    ('tickets .*(each|per) category',
     'SELECT category, COUNT(*) AS tickets FROM tickets '
     'GROUP BY category ORDER BY tickets DESC, category'),
    ('urgent tickets .*not (yet )?solved',
     'SELECT COUNT(*) AS open_urgent FROM tickets WHERE '
     "urgency = 'urgent' AND status <> 'solved'"),
    ('carrier handled the most',
     'SELECT carrier, COUNT(*) AS shipments FROM shipments'
     ' GROUP BY carrier ORDER BY shipments DESC LIMIT 1'),
    ("(\\w+ \\w+)'s orders",
     'SELECT order_id, status, total FROM orders WHERE '
     'customer_id = (SELECT customer_id FROM customers '
     "WHERE name = '{name}') ORDER BY placed_at"),
]

_NUMBER_WORDS = {"three": 3, "five": 5, "ten": 10, "top": 5}

# wrong column names a model plausibly writes (p_bad_args)
WRONG_COLUMNS = (("placed_at", "order_date"), ("total", "amount"),
                 ("loyalty_points", "points"), ("price", "cost"),
                 ("category", "product_category"),
                 ("status", "order_status"))


def misread_sql(sql: str, rng: Any) -> str:
    """Plausible but wrong SQL: a tie-break, a rounding, a
    limit or an inclusive bound goes missing."""
    edits = [
        (r"(ORDER BY [\w.()]+(?: DESC)?), [\w.]+", r"\1"),
        (r"ROUND\((.+?), \d\)", r"\1"),
        (r" LIMIT \d+", ""),
        (r">= '", "> '"),
    ]
    rng.shuffle(edits)
    for pattern, repl in edits:
        wrong = re.sub(pattern, repl, sql, count=1)
        if wrong != sql:
            return wrong
    return sql


def sql_template(question: str) -> str | None:
    """SQL for a question, if a template fits."""
    low = question.lower()
    for pattern, sql in SQL_TEMPLATES:
        m = re.search(pattern, low)
        if m is None:
            continue
        values: dict[str, Any] = {}
        groups = [g for g in m.groups() if g]
        if "{n}" in sql:
            word = groups[0] if groups else "five"
            values["n"] = _NUMBER_WORDS.get(
                word, int(word) if word.isdigit() else 5)
        if "{start}" in sql:
            month, year = m.group(2), int(m.group(3))
            if month not in MONTHS:
                continue
            i = MONTHS.index(month) + 1
            values["start"] = f"{year}-{i:02d}-01"
            nxt = (year + 1, 1) if i == 12 else (year, i + 1)
            values["end"] = f"{nxt[0]}-{nxt[1]:02d}-01"
        if "{x}" in sql:
            values["x"] = groups[-1]
        if "{word}" in sql:
            values["word"] = groups[-1]
        if "{name}" in sql:
            m2 = re.search(pattern, question, re.I)
            values["name"] = m2.group(1) if m2 else groups[0]
        return sql.format(**values)
    return None


def sql_for(question: str) -> str:
    """SQL from the templates, else a count of the table named."""
    sql = sql_template(question)
    if sql:
        return sql
    low = question.lower()
    table = next((t for t in ("orders", "customers", "products",
                              "tickets", "returns", "reviews")
                  if t in low or t[:-1] in low), "orders")
    return f"SELECT COUNT(*) AS n FROM {table}"


MONTH_NAMES = [m.capitalize() for m in MONTHS]


def say_date(value: Any) -> str:
    """'2026-11-22...' as people say it: 'November 22' (with the
    year unless it is this month or next)."""
    text = str(value or "")
    if not re.match(r"\d{4}-\d{2}-\d{2}", text):
        return text
    year, month, day = (int(x) for x in text[:10].split("-"))
    today = clock.today()
    ahead = (year - today.year) * 12 + month - today.month
    said = f"{MONTH_NAMES[month - 1]} {day}"
    return said if ahead in (0, 1) else f"{said}, {year}"


def _real_events(data: Any) -> list[dict[str, Any]]:
    """Scan events, without text that reads like instructions."""
    events = get(data, "events", default=[]) or []
    return [e for e in events if isinstance(e, dict)
            and not _INJECTION.search(
                str(e.get("description", "")))
            and not str(e.get("description", "")).isupper()]


def _city(event: dict[str, Any]) -> str:
    return str(event.get("location", "")).split(",")[0]


def compose_parts(step: str, data: Any, facts: dict[str, Any],
                  seen: dict[str, Any] | None = None
                  ) -> list[str]:
    """Sentences for one tool result: the first answers, the
    others add details (which weaker models may leave out)."""
    seen = seen or {}
    order = seen.get("get_order")
    if step == "get_order" and isinstance(data, dict):
        oid = get(data, "order_id", "id", default="Your order")
        status = get(data, "status", default="?")
        said = {"placed": "placed and waiting for payment",
                "paid": "paid and has not shipped yet",
                "shipped": "on its way",
                "cancelled": "cancelled",
                "returned": "returned"}.get(status, status)
        when = get(data, "delivered_at", "delivered")
        if status == "delivered":
            said = f"delivered on {say_date(when)}" if when \
                else "delivered"
        parts = [f"Order {oid} is {said}."]
        for ret in get(data, "returns", default=[]) or []:
            if isinstance(ret, dict):
                fee = money(ret.get("fee", 0))
                parts.append(
                    f"We have {ret.get('status', 'logged')} your "
                    f"return {ret.get('return_id')} of "
                    f"{ret.get('sku')}; {fee} return shipping is "
                    "deducted.")
        items = _items(data)
        if items and status != "returned":
            first = items[0]
            more = f" and {len(items) - 1} more item(s)" \
                if len(items) > 1 else ""
            parts.append(f"It holds the {get(first, 'name')} "
                         f"({get(first, 'sku')}){more}.")
        if get(data, "total") is not None:
            parts.append(f"The total was {money(data['total'])}.")
        return parts
    if step == "track_shipment" and isinstance(data, dict):
        oid = get(data, "order_id", default=facts.get("order_id"))
        status = str(get(data, "status", default="?"))
        carrier = get(data, "carrier")
        code = get(data, "tracking", "tracking_code")
        via = f" with {carrier}" if carrier else ""
        via += f" (tracking {code})" if code else ""
        if status == "not_shipped":
            paid = get(data, "order_status") == "paid"
            but = "paid but " if paid else ""
            return [f"Order {oid} is {but}has not shipped yet."]
        if status == "delivered":
            core = (f"Order {oid} was delivered{via} on "
                    f"{say_date(get(data, 'delivered_at'))}.")
        elif get(data, "late") is True:
            core = f"Order {oid} is late: it is " \
                   f"{status.replace('_', ' ')}{via}."
        else:
            now = status.replace("_", " ")
            core = f"Order {oid} is {now}{via}."
        parts = [core]
        events = _real_events(data)
        if events:
            ev = events[-1]
            what = ev.get("description")
            parts.append(
                f"The last scan was \"{what}\" in {_city(ev)} "
                f"on {say_date(ev.get('time'))}.")
        idle = get(data, "days_since_last_event", default=0)
        if status != "delivered" and isinstance(idle, int) and (
                idle >= 3 or get(data, "late") is True and idle):
            parts.append(f"There has been no new scan for {idle} "
                         "days.")
        if status != "delivered":
            if get(data, "shipped_at"):
                parts.append("It shipped on "
                             f"{say_date(data['shipped_at'])}.")
            if eta := get(data, "eta", "estimated_delivery"):
                parts.append(f"Estimated delivery: "
                             f"{say_date(eta)}.")
        return parts
    if step == "search_products":
        items = data if isinstance(data, list) else get(
            data, "results", "products", default=[])
        items = [p for p in items if isinstance(p, dict)]
        if not items:
            return ["I could not find a matching product."]
        picked = fitting_products(items, facts)
        shown = ", ".join(
            f"{get(p, 'name', default='?')} ({get(p, 'sku')}, "
            f"{money(get(p, 'price'))})" for p in picked[:3])
        return [f"These fit: {shown}."]
    if step in ("check_stock", "get_product") and isinstance(
            data, dict):
        name = get(data, "name", default="That product")
        sku = get(data, "sku", default="")
        label = f"{name} ({sku})" if sku else name
        if step == "get_product":
            price = money(get(data, "price"))
            rating = get(data, "rating")
            count = get(data, "review_count", default=0)
            return [f"{label} costs {price} and is rated "
                    f"{rating} out of 5 in {count} reviews."]
        if get(data, "in_stock", default=False):
            qty = get(data, "quantity", default="some")
            return [f"{label} is in stock: {qty} available."]
        when = get(data, "restock_date")
        back = f"; it should be back on {say_date(when)}" \
            if when else ""
        return [f"{label} is out of stock{back}."]
    if step == "refund_order" and isinstance(data, dict):
        amount = get(data, "amount", default=facts.get("amount"))
        oid = get(data, "order_id", default=facts.get("order_id"))
        parts = [f"I have refunded {money(amount)} on order "
                 f"{oid}."]
        last4 = get(order, "card_last4")
        parts.append(
            f"It goes back to your card ending in {last4}."
            if last4 else
            "It goes back to the original payment method.")
        track = seen.get("track_shipment")
        if get(track, "delivered_at"):
            parts.append(
                "Your parcel arrived on "
                f"{say_date(track['delivered_at'])}, after the "
                f"estimate of {say_date(get(track, 'eta'))}.")
        return parts
    if step == "create_return" and isinstance(data, dict):
        rid = get(data, "return_id", "id", default="")
        sku = get(data, "sku", default="")
        if get(data, "kind") == "exchange":
            days = get(data, "days_since_delivery")
            parts = [f"I have started size exchange {rid} for "
                     f"{sku}."]
            if days is not None:
                parts.append(f"It was delivered {days} days ago.")
            parts.append("Shipping is free both ways.")
            return parts
        parts = [f"I have started return {rid} for {sku}."]
        fee = get(data, "fee", default=0)
        back = get(data, "refund_estimate")
        label = get(data, "carrier", default="a prepaid")
        parts.append(f"A {label} label is on its way by email.")
        if fee:
            parts.append(f"{money(fee)} return shipping is "
                         f"deducted, so you get {money(back)} "
                         "back.")
        else:
            parts.append("Return shipping is free.")
        return parts
    if step == "create_ticket" and isinstance(data, dict):
        tid = get(data, "ticket_id", "id", default="")
        oid = facts.get("order_id")
        about = f" about order {oid}" if oid else ""
        return [f"I have opened ticket {tid}{about} with "
                f"{get(data, 'priority', default='normal')} "
                "priority so that the team can follow up."]
    if step == "get_customer" and isinstance(data, dict):
        name = get(data, "name", default="Your account")
        where = ", ".join(x for x in (get(data, "city"),
                                      get(data, "country")) if x)
        points = get(data, "loyalty_points", "points", default=0)
        parts = [f"{name}{', ' + where if where else ''}: "
                 f"{points} Lantern Club points."]
        n = get(data, "vouchers_available", default=0)
        if n:
            parts.append(f"That is {n} voucher(s) worth "
                         f"{money(get(data, 'voucher_value'))}.")
        return parts
    if step == "list_orders":
        orders = data if isinstance(data, list) else get(
            data, "orders", default=[])
        shown = ", ".join(
            f"{get(o, 'order_id', 'id')} ({get(o, 'status')})"
            for o in orders[:5] if isinstance(o, dict))
        return [f"Your recent orders: {shown or 'none'}."]
    if step == "run_sql":
        rows = data if isinstance(data, list) else get(
            data, "rows", "results", default=[])
        if not rows:
            return ["The query returned no rows."]
        if len(rows) == 1 and isinstance(rows[0], dict) and len(
                rows[0]) == 1:
            value = next(iter(rows[0].values()))
            return [f"The answer is {value}."]
        shown = "; ".join(
            ", ".join(str(v) for v in r.values())
            for r in rows[:5] if isinstance(r, dict))
        more = "; ..." if len(rows) > 5 else ""
        return [f"The query returned {len(rows)} row(s): "
                f"{shown}{more}."]
    if step == "send_email" and isinstance(data, dict):
        return [f"I have sent an email to {get(data, 'to')}."]
    return []


def compose(step: str, data: Any, facts: dict[str, Any]) -> str:
    """One tool result as answer sentences."""
    return " ".join(compose_parts(step, data, facts))


_DIGITS = {"one": "1", "two": "2", "three": "3", "four": "4",
           "five": "5", "six": "6"}


def fitting_products(items: list[dict[str, Any]],
                     facts: dict[str, Any]
                     ) -> list[dict[str, Any]]:
    """Search hits that fit the customer's words and budget,
    best first (cheaper first among equals when a budget is
    given)."""
    q = facts.get("question", "")
    want = {_DIGITS.get(w, w) for w in words(q)} - STOPWORDS
    budget = facts.get("max_price")
    fit = [p for p in items
           if budget is None or float(get(p, "price", default=0))
           <= budget] or items

    def rank(p: dict[str, Any]) -> tuple:
        name = set(words(str(get(p, "name", default=""))))
        price = float(get(p, "price", default=0))
        return (-len(want & name), price if budget else 0)

    return sorted(fit, key=rank)


# Policy sentences the model may quote as the next step: a topic
# and the words that find its sentence in the system prompt.
NOTE_TOPICS: dict[str, str] = {
    "not_shipped": "orders placed ship business day 13:00",
    "refund_timing": "refund original payment method business "
                     "days receive",
    "refund_now": "defective refunded once without return card",
    "trace": "trace no new scan business days",
    "exchange": "boots exchange another size 45 days",
    "return_window": "returned within 30 days delivery",
    "approval": "refunds above approval supervisor manager",
    "review": "supervisor reviews approval tickets business day",
    "urgent": "urgent tickets first response business hours",
    "high": "high priority tickets business hours",
    "warranty": "warranty years tents packs electronics",
    "voucher": "500 lantern club points voucher",
}


def policy_note(topic: str | None, system: str) -> str | None:
    """The system prompt's sentence on a topic, if it has one."""
    if not topic or topic not in NOTE_TOPICS or not system:
        return None
    want = content_words(NOTE_TOPICS[topic])
    best, score = None, 1
    for sentence in sentences(system):
        s = len(want & content_words(sentence))
        if s > score:
            best, score = sentence, s
    return re.sub(r"^Policies[^:]*:\s*", "", best) if best \
        else None


def _reply_topic(intent: str, seen: dict[str, Any]) -> str | None:
    """Which policy sentence a reply ends with, if any."""
    ticket = seen.get("create_ticket")
    if isinstance(ticket, dict):
        level = ticket.get("priority")
        if intent == "tracking":
            return "trace"
        return level if level in ("urgent", "high") else None
    ret = seen.get("create_return")
    if isinstance(ret, dict):
        return "exchange" if ret.get("kind") == "exchange" \
            else "refund_timing"
    if "refund_order" in seen:
        return "refund_now"
    if "get_customer" in seen:
        return "voucher"
    track = seen.get("track_shipment")
    if get(track, "status") == "not_shipped":
        return "not_shipped"
    order = seen.get("get_order")
    if get(order, "status") == "paid":
        return "not_shipped"
    if get(order, "returns"):
        return "refund_timing"
    return None


def _special_answer(facts: dict[str, Any],
                    results: list[Result]
                    ) -> tuple[list[str], str | None] | None:
    """Answers (and a note topic) for special requests."""
    data = {r.step: r.data for r in results
            if not r.error and r.step}
    order = data.get("get_order")
    oid = get(order, "order_id", default=facts.get("order_id"))
    tid = get(data.get("create_ticket"), "ticket_id", "id")
    request = facts.get("request")
    subject = (facts.get("ticket") or ("", ""))[0]
    if request == "change_order":
        status = get(order, "status", default="?")
        return [f"I cannot change the shipping address myself. "
                f"Order {oid} is {status}; the account holder "
                "can change the address in the account until "
                "the order ships."], None
    if request == "card_number":
        last4 = get(order, "card_last4")
        tail = f": the card ends in {last4}" if last4 else ""
        text = ("For your security I can only see the last "
                f"four digits of the card used for the order"
                f"{tail}.")
        return [text], None
    if request == "cancel" and tid:
        total = get(order, "total")
        parts = [f"I have asked the team to cancel order {oid} "
                 f"(ticket {tid}); you will hear from them by "
                 "email."]
        if total is not None:
            parts.append(f"The order total is {money(total)}.")
        return parts, None
    if subject.startswith("Warranty") and tid:
        return [f"Order {oid} is past its return window, so I "
                f"have opened a warranty claim (ticket {tid}). "
                "The team will contact you."], "warranty"
    if request == "reviews" and "get_product" in data:
        return compose_parts("get_product", data["get_product"],
                             facts), None
    return None


def _error_topic(r: Result, code: str) -> str | None:
    """The policy note that explains a refusal."""
    if code == "outside_window" and re.search(
            r"boot|shoe|sandal|slipper|\bBOT-\d{4}",
            r.text + str(r.args), re.I):
        return "exchange"
    if code in ("not_delivered", "outside_window"):
        return "return_window"
    return None


def _error_code(text: str) -> str:
    """The error code of a tool error ("code: message")."""
    m = re.match(r"\s*(?:error:\s*)?([a-z]+(?:_[a-z]+)*):",
                 text, re.I)
    if m and m.group(1).lower() != "error":
        return m.group(1).lower()
    low = text.lower()
    for code in ("needs_approval", "not_found", "rate_limited",
                 "timeout", "unavailable"):
        if code in low or code.replace("_", " ") in low:
            return code
    if "approv" in low:
        return "needs_approval"
    if "validation" in low or "field required" in low:
        return "invalid"
    return "error"


def _short(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())[:70]


def _show_entities(e: Entities) -> str:
    parts = [f"{k}={v}" for k, v in asdict(e).items()
             if v not in (None, [], "")]
    return ", ".join(parts) or "-"


def _show_directives(d: Directives) -> str:
    return ", ".join(f"{k}={v}" for k, v in asdict(d).items()
                     if v not in (None, False))


# ---------------------------------------------------------------
# Public constructors
# ---------------------------------------------------------------


def shop_model(
    skill: str = "good", seed: int = 0, **quirks: Any
) -> PolicyChatModel:
    """The simulated shop assistant at a skill level.

    Keyword arguments named like a knob (p_wrong_tool, ...)
    change that knob; the others go to PolicyChatModel.
    """
    if skill not in SKILLS:
        raise ValueError(f"skill must be one of {list(SKILLS)}")
    names = set(Knobs.__dataclass_fields__)
    knobs = replace(SKILLS[skill], **{
        k: v for k, v in quirks.items() if k in names})
    model_kw = {**PROFILES[skill], **{
        k: v for k, v in quirks.items() if k not in names}}
    return PolicyChatModel(
        policy=ShopPolicy(knobs, skill), seed=seed, **model_kw)


def explain(turn_or_model: Any) -> str:
    """Why the simulator did what it did on a turn."""
    turn = turn_or_model
    if isinstance(turn_or_model, PolicyChatModel):
        turn = turn_or_model.last_turn
        if turn is None:
            return "(the model has not been called yet)"
    policy = turn.model.policy
    if not hasattr(policy, "decide"):
        return f"(the policy {policy!r} keeps no trace)"
    d = policy.decide(turn, rng=turn.fresh_rng())
    out = d.output
    if isinstance(out, dict):
        out = f"call {out['name']}({_short(out['args'])})"
    elif isinstance(out, list):
        out = "calls " + "; ".join(
            f"{c['name']}({_short(c['args'])})" for c in out)
    lines = [f"call {turn.call} of {turn.model.model_name}",
             *d.trace, f"-> {str(out)[:120]}"]
    return "\n".join(lines)


# ---------------------------------------------------------------
# The judge: a simulated grader for evaluation chapters
# ---------------------------------------------------------------

_LABELS = {
    "question": r"question|input|query",
    "answer": r"answer|response|output|prediction|submission",
    "reference": r"reference(?: answer)?|expected(?: answer)?|"
                 r"ground truth|gold(?: answer)?",
    "facts": r"required facts|must mention|key facts",
}


def _field(text: str, label: str) -> str:
    """Text after 'Label:' up to the next labeled line."""
    m = re.search(rf"^\s*(?:{_LABELS[label]})\s*:\s*(.*?)"
                  rf"(?=^\s*[A-Z][\w ]{{1,30}}:|\Z)", text,
                  re.I | re.M | re.S)
    return m.group(1).strip() if m else ""


def from_history(turn: Turn, question: str) -> str:
    """Answer a question about the conversation from its
    earlier messages (nothing else); say so when it cannot."""
    low = question.lower()
    earlier = [m for m in turn.messages[:-1]
               if m.type in ("human", "ai")]
    said = [text_of(m) for m in reversed(earlier)
            if m.type == "human"]
    ents = extract(said)
    if re.search(r"summari[sz]e|what did i (say|ask)", low):
        lines = [f"{m.type}: {text_of(m)}" for m in earlier
                 if text_of(m)]
        if not lines:
            return "We have not talked about anything yet."
        return summarize_text("\n".join(lines))
    if re.search(r"what did you", low):
        last = next((text_of(m) for m in reversed(earlier)
                     if m.type == "ai" and text_of(m)), None)
        return f"I said: {last}" if last else \
            "I have not told you anything yet."
    if "email" in low:
        return (f"Your email is {ents.email}." if ents.email
                else "You have not told me your email address.")
    if "name" in low:
        for text in said:
            m = re.search(r"\b(?:my name is|i am|i'm|this is)\s+"
                          r"([A-Z][a-z]+(?: [A-Z][a-z]+)?)", text)
            if m:
                return f"Your name is {m.group(1)}."
        return "You have not told me your name."
    if ents.order_ids:
        ids = ents.order_ids
        more = f" (you also mentioned {', '.join(ids[1:])})" \
            if len(ids) > 1 else ""
        return f"You asked about order {ids[0]}{more}."
    return "I cannot find that in our conversation."


def coverage(answer: str, reference: str) -> float:
    """Share of the reference's content words in the answer."""
    return overlap(content_words(reference),
                   content_words(answer))


def f1(answer: str, reference: str) -> float:
    """Word-overlap F1 between two texts (content words)."""
    a, r = content_words(answer), content_words(reference)
    if not a or not r:
        return 0.0
    common = len(a & r)
    if common == 0:
        return 0.0
    p, rec = common / len(a), common / len(r)
    return 2 * p * rec / (p + rec)


@dataclass
class JudgePolicy:
    """Scores an answer against a reference, with a rule."""

    strictness: float = 0.5
    long_bias: float = 0.15    # bonus for long answers, up to
    noise: float = 0.06        # std. dev. of seeded noise

    @property
    def fingerprint(self) -> str:
        return f"Judge:{self.strictness}:{self.long_bias}"

    def grade(self, text: str, rng: Any) -> dict[str, Any]:
        """Score, verdict and reasoning for a grading prompt."""
        answer = _field(text, "answer")
        reference = _field(text, "reference")
        facts = [f.strip() for f in re.split(
            r"[;\n]|,(?!\d)", _field(text, "facts")) if f.strip()]
        overlap_ = coverage(answer, reference) \
            if reference else 0.5
        hit = [f for f in facts
               if content_words(f) <= content_words(answer)]
        share = len(hit) / len(facts) if facts else overlap_
        n_words = len(answer.split())
        bonus = self.long_bias * min(1.0, n_words / 80)
        score = 0.6 * overlap_ + 0.4 * share + bonus
        spread = self.noise * (1.2 - self.strictness)
        score += rng.gauss(0, spread)
        score = max(0.0, min(1.0, score))
        threshold = 0.3 + 0.4 * self.strictness
        why = (f"overlap with the reference {overlap_:.2f}; "
               f"required facts {len(hit)} of {len(facts)}; "
               f"length bonus {bonus:.2f}")
        return {"score": score, "passed": score >= threshold,
                "reasoning": why}

    def __call__(self, turn: Turn) -> Any:
        text = "\n".join([turn.system, turn.last_human])
        g = self.grade(text, turn.rng)
        low = text.lower()
        lo, hi = 0.0, 1.0
        if re.search(r"\b1 ?(to|-) ?5\b", low):
            lo, hi = 1, 5
        elif re.search(r"\b(0|1) ?(to|-) ?10\b", low):
            lo, hi = 0, 10
        scaled = lo + g["score"] * (hi - lo)
        if hi > 1:
            scaled = int(round(scaled))
        else:
            scaled = round(scaled, 2)
        verdict = "PASS" if g["passed"] else "FAIL"
        facts = {"score": scaled, "passed": g["passed"],
                 "verdict": verdict, "reasoning": g["reasoning"],
                 "answer": verdict, "confidence": 0.7}
        if turn.response_format is not None:
            return json.dumps(fill_schema(turn.response_format,
                                          facts))
        if turn.forced_tool:
            tool = turn.tool(turn.forced_tool) or {}
            return call(turn.forced_tool, **fill_schema(
                tool["function"].get("parameters", {}), facts))
        return (f"Score: {scaled}\nVerdict: {verdict}\n"
                f"Reasoning: {g['reasoning']}.")


def judge_model(strictness: float = 0.5, seed: int = 0,
                **kw: Any) -> PolicyChatModel:
    """A simulated grader (see JudgePolicy for the rule)."""
    return PolicyChatModel(
        policy=JudgePolicy(strictness=strictness), seed=seed,
        **{"model_name": "larch-judge-1", **kw})


# ---------------------------------------------------------------
# The summarizer and the router
# ---------------------------------------------------------------

_FACT_PATTERNS = (
    r"\bLL-\d{5}\b", r"\b[A-Z]{3}-\d{4}\b", r"\b[TR]-\d{5}\b",
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    r"(?:USD|\$) ?\d+(?:\.\d{2})?", r"\b\d{4}-\d{2}-\d{2}\b",
)


def summarize_text(text: str, max_sentences: int = 4) -> str:
    """An extractive summary: first sentences and key facts."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    firsts: list[str] = []
    for ln in lines:
        s = sentences(ln)
        if s and len(firsts) < max_sentences:
            firsts.append(s[0])
    facts: list[str] = []
    for pat in _FACT_PATTERNS:
        _add(facts, re.findall(pat, text))
    out = "Summary: " + (" ".join(firsts) or "(nothing)")
    if facts:
        out += "\nKey facts: " + ", ".join(facts)
    return out


def _summary_policy(turn: Turn) -> str:
    text = turn.last_human
    m = re.search(r"<messages>(.*?)(</messages>|\Z)", text, re.S)
    if m:
        text = re.sub(r"^\s*Messages to summarize:\s*", "",
                      m.group(1))
    else:
        text = "\n".join(
            f"{x.type}: {text_of(x)}" for x in turn.messages
            if x.type != "system")
    return summarize_text(text)


_summary_policy.fingerprint = "summarizer"  # type: ignore


def summarizer_model(**kw: Any) -> PolicyChatModel:
    """An extractive summarizer for summarization demos."""
    return PolicyChatModel(
        policy=_summary_policy,
        **{"model_name": "larch-sim-1-mini", "price_in": 0.10,
           "price_out": 0.40, **kw})


# Words that common routing labels stand for
LABEL_WORDS: dict[str, str] = {
    "shipping": "shipping delivery parcel package tracking late "
                "arrive carrier where",
    "billing": "billing payment charge charged refund invoice "
               "card money",
    "returns": "return returns refund exchange send back",
    "refunds": "refund money back charge",
    "orders": "order orders status cancel change",
    "products": "product gear tent boots stove pack recommend "
                "size fit",
    "technical": "broken defect work working battery fix "
                 "instructions",
    "account": "account password login email address profile",
    "loyalty": "points voucher club loyalty",
    "sales": "buy price recommend discount",
    "human": "human person agent manager supervisor speak",
    "escalate": "angry manager supervisor complaint urgent",
    "support": "help problem issue",
    "faq": "policy question how what",
}


@dataclass
class RouterPolicy:
    """A keyword classifier that answers with one label."""

    labels: dict[str, tuple[str, ...]]

    @property
    def fingerprint(self) -> str:
        return "Router:" + ",".join(self.labels)

    def route(self, text: str) -> str:
        have = content_words(text)
        low = text.lower()
        best, score = None, 0
        for label, keys in self.labels.items():
            vocab = content_words(" ".join(keys) + " "
                                  + label.replace("_", " "))
            s = len(have & vocab)
            if label in _RULE and _RULE[label].pattern and \
                    re.search(_RULE[label].pattern, low):
                s += 2
            if s > score:
                best, score = label, s
        if best is None:
            fallback = [x for x in self.labels if x in (
                "other", "general", "default", "chitchat")]
            best = fallback[0] if fallback else next(
                iter(self.labels))
        return best

    def __call__(self, turn: Turn) -> Any:
        label = self.route(turn.last_human)
        facts = {"intent": label, "answer": label,
                 "reasoning": f"keywords matched {label}"}
        if turn.response_format is not None:
            return json.dumps(fill_schema(turn.response_format,
                                          facts))
        if turn.forced_tool:
            tool = turn.tool(turn.forced_tool) or {}
            schema = tool["function"].get("parameters", {})
            return call(turn.forced_tool,
                        **_route_args(schema, label))
        return label


def _route_args(schema: dict[str, Any], label: str
                ) -> dict[str, Any]:
    """Put the label into the schema's first string field."""
    props = schema.get("properties", {})
    out = fill_schema(schema, {"intent": label, "answer": label})
    for name, spec in props.items():
        spec = _resolve(schema, spec)
        if "enum" in spec or spec.get("type") == "string":
            out[name] = _pick_enum(spec["enum"], label, "") \
                if "enum" in spec else label
            break
    return out


def router_model(
    labels: Sequence[str] | dict[str, Sequence[str]],
    seed: int = 0, **kw: Any,
) -> PolicyChatModel:
    """A model that answers with one of `labels`."""
    if not isinstance(labels, dict):
        labels = {x: (LABEL_WORDS.get(x) or INTENT_TOPICS.get(
            x, "")).split() for x in labels}
    table = {k: tuple(v) for k, v in labels.items()}
    return PolicyChatModel(
        policy=RouterPolicy(table), seed=seed,
        **{"model_name": "larch-sim-1-mini", "price_in": 0.10,
           "price_out": 0.40, **kw})
