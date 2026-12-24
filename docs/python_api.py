"""MkDocs hook: expose the type stubs to mkdocstrings as the package rabitqlib.

The stubs live in python_bindings/, are read statically and are never imported, so
the site builds without compiling or installing the package.
"""

import ast
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from mkdocs.exceptions import PluginError
from mkdocs.plugins import event_priority

STUBS = Path(__file__).parents[1] / "python_bindings"
REFERENCE = Path(__file__).parent / "docs/api"
stage = TemporaryDirectory(prefix="rabitqlib-api-")


def check_complete():
    """Fail when a public name of the package has no entry in the reference."""
    tree = ast.parse((STUBS / "__init__.pyi").read_text(encoding="utf-8"))
    exports = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "__all__"
    )
    lines = {
        line
        for page in REFERENCE.glob("*.md")
        for line in page.read_text(encoding="utf-8").splitlines()
    }
    missing = [name for name in exports if f"::: rabitqlib.{name}" not in lines]
    if missing:
        raise PluginError(f"Add to a page in docs/docs/api: {', '.join(missing)}")


def is_overload(decorator):
    return isinstance(decorator, ast.Name) and decorator.id == "overload"


def implement_overloads(node):
    """Turn the last overload of each function into its implementation.

    A stub declares only overloads, and Griffe drops a function without an
    implementation to attach them to. The last overload accepts every call.
    """
    last = {
        member.name: member
        for member in node.body
        if isinstance(member, ast.FunctionDef)
        and any(map(is_overload, member.decorator_list))
    }
    for member in last.values():
        member.decorator_list = [d for d in member.decorator_list if not is_overload(d)]


class ReaderView(ast.NodeTransformer):
    """Rewrite a stub so that the reference shows what a caller needs."""

    def __init__(self, tree):
        # Readers cannot look up private aliases such as _Metric: show their values.
        # SupportsIndex means that any integer type works, which the pages explain.
        self.aliases = {"SupportsIndex": ast.Name("int")}
        for node in list(tree.body):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = (
                    node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                )
                if re.match("_[A-Z]", target.id):
                    self.aliases[target.id] = node.value
                    tree.body.remove(node)

    def visit_Name(self, node):
        value = self.aliases.get(node.id)
        return self.visit(value) if value else node

    def visit_ClassDef(self, node):
        self.generic_visit(node)
        for member in node.body:
            # The page merges __init__ into its class, whose docstring repeats it.
            if getattr(member, "name", None) == "__init__":
                repeated = ast.get_docstring(member)
                if repeated and repeated in ast.get_docstring(node):
                    member.body[0] = ast.Expr(ast.Constant(...))
        implement_overloads(node)
        return node

    def visit_Module(self, node):
        self.generic_visit(node)
        implement_overloads(node)
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            # Griffe takes the first of {4, 8, 32} as the default; with Literal it
            # reads the default from the signature.
            text = re.sub(r"(?m)^( *\w+ : )\{(.+)\}", r"\1Literal[\2]", node.value)
            # Markdown would show a bare __fspath__ in bold.
            node.value = re.sub(r"(?<![`\w])(__\w+__)(?![`\w])", r"`\1`", text)
        return node


@event_priority(100)  # before mkdocstrings reads its search paths
def on_config(config):
    check_complete()
    package = Path(stage.name, "rabitqlib")
    package.mkdir(exist_ok=True)
    for stub in STUBS.glob("*.pyi"):
        tree = ast.parse(stub.read_text(encoding="utf-8"))
        view = ast.unparse(ReaderView(tree).visit(tree))
        (package / f"{stub.stem}.py").write_text(view, encoding="utf-8")
    handlers = config.plugins["mkdocstrings"].config.handlers
    handlers["python"]["paths"] = [stage.name]
    return config
