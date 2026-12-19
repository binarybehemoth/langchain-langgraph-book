"""The shell of 46.2 in a local Docker container (needs Docker;
not run for the book)."""
from langchain.agents import create_agent
from langchain.agents.middleware import (DockerExecutionPolicy,
                                         ShellToolMiddleware)

from larch.models import get_model

policy = DockerExecutionPolicy(
    image="python:3.12-slim", network_enabled=False,  # no network
    read_only_rootfs=True, user="1000:1000",  # read-only, no root
    memory_bytes=512 * 1024**2, cpus="1",     # 512 MiB, one CPU
    extra_run_args=("--tmpfs", "/tmp"))       # one writable dir
shell = ShellToolMiddleware(shell_command=["/bin/sh"],
                            execution_policy=policy)   # no mount
agent = create_agent(get_model(), middleware=[shell])
