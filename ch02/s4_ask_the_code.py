"""Ask the installed code: parameters, defaults, source file."""
import inspect
import textwrap
from pathlib import Path

import langchain
from langchain.agents import create_agent

shown = []
for p in inspect.signature(create_agent).parameters.values():
    empty = p.default is inspect.Parameter.empty
    shown.append(p.name if empty else f"{p.name}={p.default!r}")
print(textwrap.fill(f"create_agent({', '.join(shown)})", 66,
                    subsequent_indent="    "))

source = Path(inspect.getsourcefile(create_agent))
where = source.relative_to(Path(langchain.__file__).parents[1])
line = inspect.getsourcelines(create_agent)[1]
print(f"defined in {where.as_posix()}, line {line}")
