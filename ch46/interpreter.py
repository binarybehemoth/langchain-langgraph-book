"""A small interpreter for code that a model writes (46.4).

check(code) -> str | None   why the code is refused, or None
run(code, data=None, *, seconds=3.0, max_chars=2000) -> str
    check, then run in a separate Python process; return what
    the code printed, its last error line, or why it was refused.
Importing this module starts nothing and writes nothing.
"""
import ast
import builtins
import json
import subprocess
import sys
import tempfile

NODES = tuple(getattr(ast, name) for name in (
    "Module Expr Assign AugAssign Name Load Store Constant BinOp "
    "UnaryOp BoolOp Compare IfExp If For Call keyword Attribute "
    "Subscript Slice List Tuple Dict Set ListComp DictComp "
    "SetComp GeneratorExp comprehension Lambda arguments arg "
    "JoinedStr FormattedValue Starred operator unaryop boolop "
    "cmpop").split())                # 39 kinds of syntax
METHODS = set("append extend get items keys values setdefault "
              "split join lower upper strip startswith endswith "
              "replace count".split())        # 16 method names
BUILTINS = ("abs all any dict enumerate float int len list max "
            "min print range round set sorted str sum tuple "
            "zip").split()                    # 20 of about 150


def check(code: str) -> str | None:
    """Return why the code is refused, or None if it may run."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error on line {e.lineno}: {e.msg}"
    for node in ast.walk(tree):
        if not isinstance(node, NODES):
            return f"{type(node).__name__} is not allowed"
        if isinstance(node, ast.Attribute) and (
                node.attr not in METHODS):
            return f"attribute .{node.attr} is not allowed"
        if isinstance(node, ast.Name) and (
                node.id.startswith("_") or node.id not in
                BUILTINS and hasattr(builtins, node.id)):
            return f"name {node.id} is not allowed"
    return None


RUNNER = """
import json, sys
job = json.loads(sys.stdin.read())
out = []
names = {n: getattr(__builtins__, n) for n in job["builtins"]}
names["print"] = lambda *a, sep=" ", end="\\n": out.append(
    sep.join(map(str, a)) + end)
try:
    exec(compile(job["code"], "<agent>", "exec"),
         {**job["data"], "__builtins__": names})
finally:                    # never more than max_chars + 1 out
    sys.stdout.write("".join(out)[:job["max_chars"] + 1])
"""


def run(code: str, data: dict | None = None, *,
        seconds: float = 3.0, max_chars: int = 2000) -> str:
    """Check the code, then run it in a separate process."""
    if reason := check(code):
        return f"refused: {reason}"
    job = json.dumps({"code": code, "data": data or {},
                      "builtins": BUILTINS,
                      "max_chars": max_chars})
    with tempfile.TemporaryDirectory() as box:   # an empty cwd
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-S", "-c", RUNNER],
                input=job, capture_output=True, text=True,
                encoding="utf-8", env={}, cwd=box,
                timeout=seconds)
        except subprocess.TimeoutExpired:
            return f"stopped after {seconds:g} s"
    if p.returncode != 0:            # the last line of the trace
        last = (p.stderr.strip().splitlines() or ["?"])[-1]
        return "error: " + last[:max_chars]
    if len(p.stdout) > max_chars:
        return p.stdout[:max_chars] + f"\n[cut at {max_chars:,}]"
    return p.stdout or "(no output: use print)"
