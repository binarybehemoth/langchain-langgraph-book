"""The Agent Server of 56.2 and a client in TypeScript."""
import subprocess
from pathlib import Path

from ch56.server_ctl import server

HERE = Path(__file__).parent

with server(port=21580) as url:          # stopped on leaving
    done = subprocess.run(["node", "client.ts", url], cwd=HERE,
                          capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
print(done.stdout + done.stderr, end="")
