"""Run one model-written calculation program in a separate, deadline-controlled process.

The program must assign its result to ``answer``. The checks below reject
imports outside a small allowlist, private attributes, and functions that
evaluate strings or reach the operating system. They are a best-effort
guard for generated arithmetic, not a security boundary: the caller also
runs this worker in an isolated interpreter with a CPU limit and a timeout.
"""

import ast
import builtins
import io
import json
import math
import sys
from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction

ALLOWED_MODULES = frozenset({
    "math", "cmath", "fractions", "decimal", "statistics", "itertools", "functools",
    "collections", "datetime", "calendar", "sympy",
})
BLOCKED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help", "memoryview",
    "sympify", "parse_expr", "lambdify", "import_module", "os", "sys", "subprocess",
    "importlib", "builtins", "shutil", "socket", "pathlib", "io", "ctypes", "pickle",
    "system", "popen", "load", "loads", "dump", "dumps", "write", "unlink", "remove",
})
SAFE_BUILTINS = (
    "abs", "all", "any", "bool", "complex", "dict", "divmod", "enumerate", "filter", "float",
    "format", "frozenset", "int", "isinstance", "iter", "len", "list", "map", "max", "min",
    "next", "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "zip", "chr", "ord", "bin", "hex", "oct", "hash",
    "ArithmeticError", "Exception", "OverflowError", "StopIteration", "TypeError",
    "ValueError", "ZeroDivisionError",
)
MAX_CODE_CHARS = 4000


def validate(code):
    if not isinstance(code, str) or not code.strip() or len(code) > MAX_CODE_CHARS:
        raise ValueError("Program is empty or too long")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if isinstance(node, ast.ImportFrom) and node.level:
                raise ValueError("Relative imports are not allowed")
            for name in names:
                if name.split(".")[0] not in ALLOWED_MODULES:
                    raise ValueError(f"Import of {name} is not allowed")
            for alias in node.names:
                if alias.name in BLOCKED_NAMES or alias.name.startswith("_"):
                    raise ValueError(f"Import of {alias.name} is not allowed")
        elif isinstance(node, ast.Name) and (node.id in BLOCKED_NAMES or node.id.startswith("__")):
            raise ValueError(f"Name {node.id} is not allowed")
        elif isinstance(node, ast.Attribute) and (node.attr in BLOCKED_NAMES or node.attr.startswith("_")):
            raise ValueError(f"Attribute {node.attr} is not allowed")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal)):
            raise ValueError(f"{type(node).__name__} is not allowed")
    return tree


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"Import of {name} is not allowed")
    module = builtins.__import__(name, globals, locals, fromlist, level)
    if name.split(".")[0] == "sympy":
        _disable_sympy_string_evaluation()
    return module


def _refuse_string_evaluation(*args, **kwargs):
    raise ValueError("SymPy string parsing is disabled in generated programs")


def _disable_sympy_string_evaluation():
    """Many SymPy functions sympify a string argument with eval; refuse that path.

    Some SymPy functions import submodules lazily, and those modules parse
    their own string constants at import time, so they are loaded first.
    """
    import importlib

    for module in ("sympy.physics.units", "sympy.stats", "sympy.calculus.util",
                   "sympy.solvers.inequalities", "sympy.ntheory"):
        importlib.import_module(module)
    import sympy.parsing.sympy_parser as parser

    parser.eval_expr = _refuse_string_evaluation
    parser.parse_expr = _refuse_string_evaluation


def to_json_value(value, depth=0):
    """Convert the program's answer into a number, a list of numbers, or text."""
    if depth > 2:
        raise ValueError("Answer is nested too deeply")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return value if abs(value) < 10**15 else float(value)
    if isinstance(value, (float, Decimal, Fraction)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Answer is not finite")
        if isinstance(value, Fraction) and value.denominator == 1:
            return int(value)
        return number
    if isinstance(value, str):
        return value.strip()[:500]
    if isinstance(value, (list, tuple)):
        if not 1 <= len(value) <= 6:
            raise ValueError("Answer sequence must have one to six items")
        return [to_json_value(item, depth + 1) for item in value]
    if "sympy" in sys.modules:
        import sympy

        if isinstance(value, sympy.Basic):
            if value.is_Integer:
                return int(value)
            if value.is_number and value.is_real:
                return float(value.evalf(30))
            return str(value)[:500]
    raise ValueError(f"Unsupported answer type {type(value).__name__}")


def run(code):
    tree = validate(code)
    safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    safe["__import__"] = _guarded_import
    namespace = {"__builtins__": safe, "__name__": "__program__"}
    with redirect_stdout(io.StringIO()):
        exec(compile(tree, "<program>", "exec"), namespace)
    if "answer" not in namespace:
        raise ValueError("Program did not assign answer")
    return to_json_value(namespace["answer"])


def _limit_resources(cpu_seconds):
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        if sys.platform.startswith("linux"):
            limit = 2 * 1024**3
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass


def main():
    request = json.load(sys.stdin)
    _limit_resources(int(request.get("cpu_seconds", 5)))
    try:
        result = {"status": "ok", "answer": run(request["code"])}
    except Exception as exc:  # Report any program failure to the caller as data.
        result = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
