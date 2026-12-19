"""Skills: the handbook's staff playbooks, loaded on demand."""
from langchain.agents import AgentState
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from larch.shop import handbook
from typing_extensions import NotRequired

PLAYBOOKS = ("hb-041", "hb-042", "hb-043", "hb-044", "hb-045",
             "hb-046", "hb-047", "hb-048", "hb-049", "hb-050",
             "hb-051", "hb-056", "hb-059", "hb-060")  # for staff


def library(ids=PLAYBOOKS) -> dict[str, handbook.Doc]:
    """Skill name (the file name without its id) -> document."""
    docs = [handbook.get(i) for i in ids]
    return {d.path.stem[7:]: d for d in docs}


def index(skills: dict) -> str:
    """One line per skill: all the prompt carries until a load."""
    lines = [f"- {name}: {d.title}" for name, d in skills.items()]
    return ("Load a playbook with load_skill before you follow "
            "it:\n" + "\n".join(lines))


class SkillState(AgentState):
    skills: NotRequired[list[str]]     # names loaded so far


def skill_loader(skills: dict):        # one library, one tool
    @tool
    def load_skill(name: str, runtime: ToolRuntime) -> Command:
        """Load the full text of one playbook by its name."""
        have = runtime.state.get("skills", [])
        if name in skills:
            text, have = skills[name].text, [*have, name]
        else:                          # a wrong name: the menu
            text = f"No playbook {name!r}: {', '.join(skills)}"
        answer = ToolMessage(text,
                             tool_call_id=runtime.tool_call_id)
        return Command(update={"skills": have,
                               "messages": [answer]})
    return load_skill
