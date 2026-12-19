"""Input cost of 1,000 conversations, with and without a cache."""
PREFIX, TURN, TURNS, N = 2_000, 150, 12, 1_000  # tokens, counts
# USD per 1M input tokens, cache-write and cache-read multipliers,
# minimum cacheable prompt (providers' pages, December 17, 2026)
CACHE = {"claude-opus-5-5": (4.00, 1.25, 0.05, 512),
         "gpt-6-luna": (0.10, 1.25, 0.10, 1_024),
         "gemini-4-hydrogen": (1.50, 1.00, 0.05, 4_096)}

history = TURN * TURNS * (TURNS + 1) // 2  # turn k sends k turns
plain = TURNS * PREFIX + history   # tokens per conversation
print(f"{'model':18}{'no cache':>10}{'cached':>10}{'saved':>7}"
      f"{'batch':>9}")
for model, (price, write, read, minimum) in CACHE.items():
    cached = plain                     # too short to cache
    if PREFIX >= minimum:              # write once, then read
        cached = PREFIX * (write + (TURNS - 1) * read) + history
    usd = [t * N * price / 1e6 for t in (plain, cached)]
    print(f"{model:18}{usd[0]:10.2f}{usd[1]:10.2f}"
          f"{1 - cached / plain:7.0%}{usd[1] / 2:9.2f}")
