"""The server's production settings, read without starting it."""
import os

from ch56.server_ctl import clean_environment

safe = clean_environment()          # no credentials, no tracing
os.environ.clear()
os.environ.update(safe)
try:
    import langgraph_api.config
except KeyError as e:
    print(type(e).__name__, e)
os.environ["REDIS_URI"] = "redis://redis.internal:6379"  # made up
from langgraph_api import config

for name in ("DATABASE_URI", "N_JOBS_PER_WORKER",
             "BG_JOB_SHUTDOWN_GRACE_PERIOD_SECS",
             "BG_JOB_MAX_RETRIES", "BG_JOB_MAX_DRAINS",
             "BG_JOB_TIMEOUT_SECS", "BG_JOB_HEARTBEAT",
             "POSTGRES_POOL_MAX_SIZE", "FF_RESUME_DRAINED_RUNS"):
    print(f"{name:34} {getattr(config, name)}")
