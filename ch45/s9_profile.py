"""A harness profile for one model: prompt and tools change."""
from textwrap import fill

from deepagents import (GeneralPurposeSubagentProfile,
                        HarnessProfile, create_deep_agent,
                        register_harness_profile)

import larch
from larch.models import scripted

def first_call():
    larch.reset()
    model = scripted("Noted.")
    agent = create_deep_agent(model, system_prompt="You write "
                              "the shop's reports.")
    agent.invoke({"messages": [("user", "Hi")]})
    turn = model.last_turn
    print(f"{turn.input_tokens:,} in:", *turn.tool_names)
    parts = turn.system.split("\n\n")
    print(fill("  system: " + " | ".join(parts), 66,
               subsequent_indent="    "))

first_call()
register_harness_profile("larch:larch-sim-1", HarnessProfile(
    base_system_prompt="Keep every report under 40 lines.",
    system_prompt_suffix="Never delete a file.",
    excluded_tools=frozenset({"delete", "glob"}),
    general_purpose_subagent=GeneralPurposeSubagentProfile(
        enabled=False)))
first_call()                             # same code, new profile
