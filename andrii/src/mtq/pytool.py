"""`run_python` tool for the model: execute short, model-written calculation code in a subprocess.

The code comes from an LLM, so it is checked before running:
- only whitelisted imports (maths/science libraries),
- no file, process, network or introspection builtins (open, exec, eval, __import__, os, sys, ...),
- a separate `python -I` process in an empty temp directory, minimal environment, hard timeout,
  truncated output.
This is a guard, not a real sandbox: the code still runs on this machine with your user rights.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ALLOWED_IMPORTS = {"math", "cmath", "fractions", "decimal", "itertools", "functools", "statistics",
                   "collections", "random", "sympy", "numpy", "scipy", "operator", "string", "re", "datetime", "calendar"}
BANNED_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars", "getattr",
                "setattr", "delattr", "breakpoint", "help", "exit", "quit", "memoryview"}
BANNED_NAMES = re.compile(r"\b(os|sys|subprocess|socket|shutil|pathlib|importlib|ctypes|requests|urllib|http|"
                          r"pickle|marshal|builtins|signal|threading|multiprocessing|asyncio)\b")
MAX_OUTPUT = 2000

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Run Python 3 code and return what it prints. Use it for any non-trivial calculation: arithmetic, "
            "algebra (sympy), modular arithmetic, combinatorics, probability and statistics, unit conversions. "
            "Always print() the results you need. Allowed imports: " + ", ".join(sorted(ALLOWED_IMPORTS)) + ". "
            "No files, network or OS access."
        ),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python code that prints the result"}},
            "required": ["code"],
        },
    },
}


FENCE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*\n(.*?)\n?\s*```\s*$", re.S)


def clean_code(code: str) -> str:
    """Strip Markdown code fences the model often wraps around its code."""
    m = FENCE.match(code or "")
    return m.group(1) if m else (code or "").strip().strip("`")


def check_code(code: str) -> str | None:
    """Return a reason to refuse the code, or None if it passes the guard."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [(node.module or "").split(".")[0]]
        else:
            mods = []
        bad = [m for m in mods if m not in ALLOWED_IMPORTS]
        if bad:
            return f"import of {bad} is not allowed"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return f"call to {node.func.id}() is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"dunder attribute {node.attr} is not allowed"
    stripped = re.sub(r"(\"\"\"|''').*?\1|\"[^\"\n]*\"|'[^'\n]*'|#.*", "", code, flags=re.S)
    m = BANNED_NAMES.search(stripped)
    if m:
        return f"use of '{m.group(0)}' is not allowed"
    return None


def run_python(code: str, timeout_s: float = 8.0) -> dict:
    """Execute guarded code. Returns {ok, output, error, dur_s}."""
    start = time.monotonic()
    code = clean_code(code)
    reason = check_code(code)
    if reason:
        return {"ok": False, "output": "", "error": f"refused: {reason}", "dur_s": 0.0}
    env = {"PYTHONIOENCODING": "utf-8", "PATH": os.environ.get("PATH", "")}
    if os.name == "nt":  # Windows needs these for Python to start
        env.update({k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP") if k in os.environ})
    with tempfile.TemporaryDirectory(prefix="mtq_py_") as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
            out, err = proc.stdout, proc.stderr
            ok = proc.returncode == 0
        except subprocess.TimeoutExpired:
            out, err, ok = "", f"timeout after {timeout_s}s", False
    err_tail = err.strip().splitlines()[-3:] if err else []
    return {"ok": ok, "output": out[:MAX_OUTPUT] + ("...[truncated]" if len(out) > MAX_OUTPUT else ""),
            "error": "\n".join(err_tail)[:500] if not ok else None, "dur_s": round(time.monotonic() - start, 3)}


def tool_message(result: dict) -> str:
    """What the model sees as the tool output."""
    if result["ok"]:
        return result["output"].strip() or "(no output: remember to print() the result)"
    return f"ERROR: {result['error']}\n{result['output']}".strip()
