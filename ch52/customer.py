"""A simulated customer who tells the shop only what it asks for.

Plain Python, no model: openevals' run_multiturn_simulation calls
it with the conversation so far and gets one message back.
"""
import re

ORDER = r"LL-\d{5}"
EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"


def hold_back(request: str) -> tuple[dict, str]:
    """The first order id and address, and the text without."""
    facts = {key: found.group() for key, pattern in
             (("order id", ORDER), ("email", EMAIL))
             if (found := re.search(pattern, request))}
    for pattern, instead in (
            (rf"\s*\((order )?{ORDER}\)", ""),      # (LL-10958)
            (rf"\b(my )?(order )?{ORDER}", "my order"),
            (rf"\b((my )?email( is|:)? )?{EMAIL}", "")):
        request = re.sub(pattern, instead, request, count=1,
                         flags=re.I)
    for messy, tidy in ((r"\(\W*\)", ""), (r"\s+([,.?!])", r"\1"),
                        (r"([?!.])[.,]+", r"\1")):
        request = re.sub(messy, tidy, request)
    return facts, " ".join(request.split()).strip(" ,")


class Customer:
    """Opens with the request alone; gives the order id and the
    email only when the shop's last reply asks for them."""

    def __init__(self, request: str, *, eager: bool = False):
        self.facts, self.opening = hold_back(request)
        self.eager = eager      # all facts at the first question

    def __call__(self, trajectory, *, turn_counter, thread_id):
        if turn_counter == 0:
            said = self.opening
        else:
            asked = str(trajectory[-1]["content"]).lower()
            tell = [k for k in self.facts if k in asked]
            if tell and self.eager:
                tell = list(self.facts)
            said = " ".join(f"My {k} is {self.facts.pop(k)}."
                            for k in tell) or "Thanks, bye."
        return {"role": "user", "content": said,
                "id": f"{thread_id}-{turn_counter}"}


def said_bye(trajectory, *, turn_counter) -> bool:
    """Stop once the customer has said goodbye."""
    return trajectory[-2]["content"] == "Thanks, bye."
