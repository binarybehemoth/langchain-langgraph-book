"""Three nightly runs of the job, each in a new process."""
import shutil
import subprocess
import sys
from pathlib import Path

from larch.shop import handbook

from ch17.reindex import STATE

shutil.rmtree(STATE, ignore_errors=True)       # a clean start
job = Path(__file__).with_name("reindex.py")
ids = [doc.id for doc in handbook.load()]
for withdrawn in ([], ["hb-011"], ids[12:]):   # memo; a bad share
    run = subprocess.run([sys.executable, job, *withdrawn],
                         capture_output=True, text=True)
    print("exit", run.returncode, run.stdout.strip())
