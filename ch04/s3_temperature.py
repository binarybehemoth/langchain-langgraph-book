"""Temperature reshapes the odds; a seed fixes the draws."""
import math
import random

# made-up scores (logits) for the token after "Your parcel is"
LOGITS = {"late": 2.0, "on": 1.5, "held": 0.8, "lost": -0.5,
          "here": -1.0}
for t in (0.2, 1.0, 2.0):                    # the temperature
    weights = [math.exp(score / t) for score in LOGITS.values()]
    probs = [w / sum(weights) for w in weights]
    pairs = zip(LOGITS, probs)
    print(f"T={t}", *(f"{k}={p:.2f}" for k, p in pairs))
    rng = random.Random(7)               # same seed every time
    print("     ", *rng.choices(list(LOGITS), probs, k=10))
