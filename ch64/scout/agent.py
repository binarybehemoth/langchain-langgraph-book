"""The deep agent: a lead, researchers, notes, a checked report.

In this book the lead is SCRIPTED (Brief.lead): LEAD is the
prompt a real model would get; the scripted model ignores it.
"""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import (AgentMiddleware,
                                         TodoListMiddleware,
                                         hook_config)
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from ch64.scout.report import assemble, check
from ch64.scout.researcher import researcher

LEAD = ("You lead a research job over the shop's handbook. Split"
        " the brief into questions with write_todos, give each"
        " question to the researcher with task, all in one"
        " message, then call write_report. Never answer a"
        " question yourself.")
REPORT = "/report.md"


def plan_of(state: dict) -> list[str]:
    return [todo["content"] for todo in state.get("todos", [])]


@tool
def write_report(title: str, runtime: ToolRuntime) -> Command:
    """Assemble /report.md from the notes, in the plan's order."""
    state = runtime.state
    text = assemble(title, plan_of(state), state.get("files", {}))
    done = ToolMessage(f"wrote {REPORT} ({len(text)} characters)",
                       tool_call_id=runtime.tool_call_id)
    return Command(update={
        "files": {REPORT: create_file_data(text)},
        "messages": [done]})


class Checked(AgentMiddleware):
    """The lead may not finish while the report has problems."""

    def __init__(self, rounds: int = 2) -> None:
        super().__init__()
        self.rounds = rounds

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        if state["messages"][-1].tool_calls:
            return None                      # not finishing yet
        files = state.get("files", {})
        report = files.get(REPORT, {}).get("content", "")
        found = check(report, plan_of(state), files)
        sent = sum(m.name == "checker" for m in state["messages"])
        if not found or sent >= self.rounds:
            return None
        return {"jump_to": "model", "messages": [HumanMessage(
            "The report is not finished: " + "; ".join(found),
            name="checker")]}


def build(lead, *, model=None, retriever=None, middleware=(),
          checkpointer=None):
    """lead: the model that plans (scripted in this chapter);
    model: the one that answers each question."""
    files = FilesystemMiddleware(tools=["read_file", "edit_file"])
    return create_deep_agent(
        lead, tools=[write_report],
        subagents=[researcher(model, retriever)],
        middleware=[TodoListMiddleware(), files, Checked(),
                    *middleware],
        system_prompt=LEAD, checkpointer=checkpointer)
