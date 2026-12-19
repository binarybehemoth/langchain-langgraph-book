"""A month of LangSmith Deployment at the rates of 2026-12-19."""
RUNTIME = (0.0675, 0.009)      # LSU per vCPU-hour, per GiB-hour
DATABASE = (0.177, 0.025)      # a dedicated server's own database
LSU, SEAT = 1.00, 39.00        # USD; Plus plan, a seat a month
MONTH = 730                    # hours


def hourly(vcpu: float, gib: float, rates=RUNTIME) -> float:
    return vcpu * rates[0] + gib * rates[1]


small = hourly(0.8, 2)                       # serverless Small
dedicated = hourly(3, 6) + hourly(1, 4, DATABASE)   # Small
print(f"an hour: serverless Small {small:.4f} LSU while it runs,"
      f"\n         dedicated Small {dedicated:.4f} LSU")
months = {"included serverless Small": 0.0,
          "2nd serverless, 8 h x 22 days": small * 8 * 22,
          "2nd serverless, always on": small * MONTH,
          "dedicated Small": dedicated * MONTH}
for name, lsu in months.items():
    usd = lsu * LSU
    print(f"{name:30} USD {usd:6.2f}"
          f"  with 3 seats {usd + 3 * SEAT:6.2f}")
