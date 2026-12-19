"""Three questions to put to a number before it is printed."""
import re

COUNTS = {"three": 3, "five": 5, "ten": 10}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def form(asks: str, rows: list[dict],
         more: bool = False) -> list[str]:
    """Can a result of this shape answer such a question?"""
    low, found = asks.lower(), []
    first = list(rows[0].values()) if rows else [None]
    if more:
        found.append("more rows than the limit: a total would"
                     " be wrong")
    if first == [None]:
        found.append("the query found nothing")
    if re.match(r"(which|who|list)\b", low) \
            and not any(isinstance(v, str) for v in first):
        found.append("the question asks for names, the result"
                     " has none")
    if re.match(r"how (many|much)\b", low) \
            and len(rows) > 1 and len(first) == 1:
        found.append("one number was asked for, several came"
                     " back")
    if re.search(r"\b(the most|most expensive)\b", low):
        wanted = next((n for word, n in COUNTS.items()
                       if word in low), 1)
        if len(rows) > wanted:
            found.append(f"{wanted} asked for, {len(rows)} came"
                         " back")
    return found


def adds_up(rows: list[dict], whole: list[dict]) -> list[str]:
    """Do the parts of a breakdown add up to the whole?"""
    parts = sum(list(row.values())[-1] for row in rows)
    total = list(whole[0].values())[-1]
    if abs(parts - total) <= 0.005 * max(1, len(rows)):
        return []
    return [f"the parts add up to {parts:,.2f}, not {total:,.2f}"]


def numbers(text: str) -> set[float]:
    """Every number in a text, without its thousands commas."""
    return {round(float(n.replace(",", "")), 2)
            for n in NUMBER.findall(text)}


def traced(answer: str, state: dict) -> list[str]:
    """Every number in the answer must come from a result, and
    the answer must quote at least one result."""
    tables = state.get("tables", {}).values()
    if not tables:
        return ["no query ran"]
    cells = [v for t in tables for row in t["rows"]
             for v in row.values()]
    words = [v for v in cells if isinstance(v, str) and v]
    results = numbers(" ".join(state.get("printed", []) + words))
    results |= {round(float(v), 2) for v in cells
                if isinstance(v, (int, float))}
    results |= {float(len(t["rows"])) for t in tables}
    asked = numbers(" ".join([state["messages"][0].text,
                              *(t["sql"] for t in tables)]))
    said = numbers(answer)
    found = [f"{n:g} is in no result"
             for n in sorted(said - results - asked)]
    if not said & results and not any(
            w.lower() in answer.lower() for w in words):
        found.append("the answer quotes no result")
    return found
