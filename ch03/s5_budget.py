"""An estimate for 400 tickets, then a budget that stops."""
import larch
from larch import cost, shop, tokens
from larch.cost import Budget, BudgetExceeded
from larch.models import get_model

TRIAGE = "Label this ticket with a category and an urgency."
larch.reset()
bodies = [t["body"] for t in
          shop.default().query("SELECT body FROM tickets")]
n_in = sum(tokens.count_messages([("system", TRIAGE),
                                  ("user", b)]) for b in bodies)
est = {"input_tokens": n_in, "output_tokens": 25 * len(bodies)}
print(f"estimate: {len(bodies)} tickets,",
      f"USD {cost.cost(est, 'larch-sim-1'):.4f}")
budget = Budget(max_usd=0.01)
model = get_model()
try:
    for body in bodies:
        model.invoke([("system", TRIAGE), ("user", body)],
                     config={"callbacks": [budget]})
except BudgetExceeded as error:
    print(f"stopped after {budget.calls} calls: {error}")
print(f"paid: USD {budget.usd:.6f} for {budget.tokens} tokens")
