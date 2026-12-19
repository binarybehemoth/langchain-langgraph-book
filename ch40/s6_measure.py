"""The refund workflow as a graph (36.3) and as functions (40.4.1):
logical lines of code and what each run leaves in its saver."""
import ast
import inspect

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import larch
from larch.show import table

from ch36 import refund_flow
from ch40 import refund_func as functional


class Strip(ast.NodeTransformer):
    """Drop docstrings and the test hooks of 36.3 (at, hook)."""
    def visit_Expr(self, node):
        value = node.value
        if isinstance(value, ast.Constant) and isinstance(
                value.value, str):
            return None
        if isinstance(value, ast.Call) and getattr(
                value.func, "id", "") == "at":
            return None
        return node

    def visit_FunctionDef(self, node):
        if node.name == "at":
            return None
        self.generic_visit(node)
        node.body = node.body or [ast.Pass()]
        return node


def lines_of(module, names) -> int:
    """Logical lines (as ast.unparse writes them) of some
    top-level definitions of a module."""
    tree = Strip().visit(ast.parse(inspect.getsource(module)))
    return sum(len(ast.unparse(node).splitlines())
               for node in tree.body
               if getattr(node, "name", None) in names)


def saved(app, saver, request, thread) -> tuple[int, int]:
    """Run one request (approving a pause) and count what the
    saver holds for its thread: checkpoints and writes."""
    larch.reset()                        # a fresh shop each time
    cfg = {"configurable": {"thread_id": thread}}
    out = app.invoke(request, cfg)
    if "__interrupt__" in out:
        app.invoke(Command(resume={"approved": True,
                                   "reviewer": "ST-03"}), cfg)
    checkpoints = list(saver.list(cfg))
    writes = sum(len(w) for key, w in saver.writes.items()
                 if key[0] == thread)
    return len(checkpoints), writes


larch.reset()
graph_saver = InMemorySaver()
graph = refund_flow.build(checkpointer=graph_saver)
func_saver = functional.refund_func.checkpointer
rows = [["logical lines of code",
         lines_of(refund_flow, {"RefundState", "build"}),
         lines_of(functional, {"lookup", "refund", "notify",
                               "refund_func"})]]
for name, request in ("S6", refund_flow.S6), ("S3", refund_flow.S3):
    g = saved(graph, graph_saver, request, name)
    f = saved(functional.refund_func, func_saver, request, name)
    rows.append([f"{name}: checkpoints", g[0], f[0]])
    rows.append([f"{name}: writes saved", g[1], f[1]])
table(rows, ["refund workflow", "graph", "functions"])
