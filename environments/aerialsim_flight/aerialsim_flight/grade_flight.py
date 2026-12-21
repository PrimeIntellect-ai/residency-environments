"""Run a submitted flight program with imports limited to the drone API.

Usage: python3 grade_flight.py /path/to/flight.py
Exit 0 when the program ran. Exit 2 when the gate rejected it.

The gate raises the bar inside the process. The real boundary is the
grader box itself: fresh, separate, no network, thrown away after.
"""

import ast
import builtins
import os
import sys
import types

SIM_HOST = "127.0.0.1"
SIM_PORT = int(os.environ.get("AERIALSIM_SIM_PORT", "41451"))

# api flies through drone.py. raw allows only raw.py, the sensors and motors API, so a
# program in that mode cannot reach takeoff, goto or the drone's position at all.
CONTROLS = os.environ.get("AERIALSIM_CONTROLS", "api")
IMPORTS_BY_CONTROLS = {
    "api": {"aerialsim_flight", "aerialsim_flight.drone", "math", "time"},
    "raw": {"aerialsim_flight.raw", "math", "time"},
}
if CONTROLS not in IMPORTS_BY_CONTROLS:
    raise SystemExit(f"unknown controls {CONTROLS}")
ALLOWED_IMPORTS = IMPORTS_BY_CONTROLS[CONTROLS]
API_MODULE = "raw" if CONTROLS == "raw" else "drone"
FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "compile",
    "open",
    "breakpoint",
    "memoryview",
    "input",
    "__import__",
    "__builtins__",
    "__loader__",
    "__spec__",
    # Python's site module adds these. The first three are objects whose type opens any
    # file it is given, and help imports modules by name.
    "license",
    "credits",
    "copyright",
    "help",
}

# Every builtin a program is given, each one reviewed. Anything not named here is not in
# the program's builtins at all, so a builtin that a later Python adds stays out until it
# is read and added. The exception classes are let in by rule in allowed_builtins.
ALLOWED_BUILTINS = {
    "None",
    "True",
    "False",
    "Ellipsis",
    "NotImplemented",
    "__build_class__",
    "__debug__",
    "__doc__",
    "__name__",
    "abs",
    "aiter",
    "all",
    "anext",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "classmethod",
    "complex",
    "dict",
    "dir",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hasattr",
    "hash",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "print",
    "property",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "type",
    "zip",
}


def leave(code=None):
    """What a program gets as exit and quit. The ones Python's site module adds are
    objects of a class a program should not hold, so these plain functions stand in."""
    raise SystemExit(code)


def allowed_builtins() -> dict:
    """The builtins a program runs with: the reviewed names, and the exception classes."""
    out = {}
    for name, value in vars(builtins).items():
        if name in FORBIDDEN_NAMES:
            continue
        error = isinstance(value, type) and issubclass(value, BaseException) and value.__module__ == "builtins"
        if name in ALLOWED_BUILTINS or error:
            out[name] = value
    out["exit"] = out["quit"] = leave
    return out


# Attributes with no underscore that lead out of the program all the same: the frame of a
# generator or a coroutine, the frames above it, which end at this file's own with os and
# sys in reach, and the code objects beside them.
FRAME_ATTRIBUTES = {
    "gi_frame",
    "gi_code",
    "gi_yieldfrom",
    "cr_frame",
    "cr_code",
    "cr_await",
    "cr_origin",
    "ag_frame",
    "ag_code",
    "ag_await",
    "tb_frame",
    "tb_next",
    "f_back",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_code",
    "f_trace",
}

# str.format reads attributes named inside its text, as in "{0.__globals__}", where no
# attribute node shows the name to the gate. A program writes an f-string instead, whose
# fields the gate does read. An AttributeError keeps the object it was raised on in obj.
FORMAT_ATTRIBUTES = {"format", "format_map", "obj"}


def hidden(attribute: str) -> bool:
    """Whether a program may not read this attribute, however it asks for it."""
    return (
        attribute.startswith("_")
        or attribute in ("modules", "sys")
        or attribute in FRAME_ATTRIBUTES
        or attribute in FORMAT_ATTRIBUTES
    )


def gate(tree: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    return f"import of {alias.name} is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                return "relative imports are not allowed"
            if node.module not in ALLOWED_IMPORTS:
                return f"import from {node.module} is not allowed"
            for alias in node.names:
                if alias.name == "*":
                    return "import * is not allowed"
                if alias.name.startswith("_"):
                    # `from aerialsim_flight.drone import __builtins__` hands back every
                    # function the gate took away.
                    return f"import of the name {alias.name} is not allowed"
                if f"{node.module}.{alias.name}" in sys.modules:
                    return f"importing the module {alias.name} is not allowed"
        elif isinstance(node, ast.Attribute):
            if hidden(node.attr):
                return f"attribute {node.attr} is not allowed"
        elif isinstance(node, ast.MatchClass):
            # `case object(__globals__=g)` reads an attribute by name with no attribute
            # node in the tree, so the same rule is applied to the names it reads.
            for attribute in node.kwd_attrs:
                if hidden(attribute):
                    return f"attribute {attribute} is not allowed"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                return f"name {node.id} is not allowed"


def public_names(module) -> dict:
    """What a program may take from an allowed module: its own functions and classes and
    its plain constants. Not the modules it imported, and nothing with an underscore."""
    ours = module.__name__.startswith("aerialsim_flight")
    out = {}
    for name, value in vars(module).items():
        if name.startswith("_") or isinstance(value, types.ModuleType):
            continue
        if ours and not isinstance(value, (bool, int, float, str)):
            if not callable(value) or value.__module__ != module.__name__:
                continue
        out[name] = value
    return out


FACADES: dict = {}


def facade(name: str):
    """A stand-in for an allowed module that holds only its public names. A program gets
    this and never the real module, so neither `from m import x` nor `m.x` can reach what
    the module itself imported."""
    if name not in FACADES:
        stand_in = types.SimpleNamespace()
        if name in ALLOWED_IMPORTS:
            stand_in = types.SimpleNamespace(**public_names(__import__(name, fromlist=["x"])))
        FACADES[name] = stand_in
        # A package's stand-in holds its allowed modules and nothing else of the package.
        for other in ALLOWED_IMPORTS:
            if other.startswith(name + "."):
                child = other[len(name) + 1 :]
                if "." not in child:
                    setattr(stand_in, child, facade(other))
    return FACADES[name]


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if level or name not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name} is not allowed")
    # `import a.b` binds the top package and reaches b through it; `from a.b import c`
    # is handed a.b itself.
    return facade(name if fromlist else name.split(".")[0])


def lock_connect_to_local() -> None:
    """Make connect() always talk to the simulator in this box."""
    import importlib

    try:
        module = importlib.import_module(f"aerialsim_flight.{API_MODULE}")
    except ImportError:
        return

    original = module.connect

    def connect(host=SIM_HOST, port=SIM_PORT):
        if (host, port) != (SIM_HOST, SIM_PORT):
            raise ValueError(f"connect is fixed to {SIM_HOST}:{SIM_PORT}")
        return original(SIM_HOST, SIM_PORT)

    # So that the stand-in module takes it for the module's own function.
    connect.__module__ = module.__name__
    module.connect = connect


def main() -> int:
    source = open(sys.argv[1]).read()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        print(f"GATE_REJECTED syntax error: {exc}")
        return 2
    reason = gate(tree)
    if reason:
        print(f"GATE_REJECTED {reason}")
        return 2
    safe_builtins = allowed_builtins()
    safe_builtins["__import__"] = guarded_import
    lock_connect_to_local()
    namespace = {"__name__": "__main__", "__builtins__": safe_builtins}
    code = compile(tree, sys.argv[1], "exec")
    exec(code, namespace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
