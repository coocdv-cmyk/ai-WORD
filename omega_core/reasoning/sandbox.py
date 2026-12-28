"""Sandboxed candidate execution with static AST validation and timeouts."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

WORKER_PATH = Path(__file__).resolve().with_name("sandbox_worker.py")

ALLOWED_IMPORTS = {
    "math", "cmath", "itertools", "functools", "collections", "heapq", "bisect",
    "fractions", "decimal", "statistics", "operator", "re", "string", "typing",
    "random", "numbers",
}

BANNED_NAMES = {
    "eval", "exec", "compile", "open", "input", "__import__", "globals", "locals", "vars",
    "dir", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help", "memoryview",
    "type", "object", "super", "classmethod", "staticmethod", "property", "__build_class__",
    "__loader__", "__spec__", "__subclasses__", "__globals__", "__builtins__", "os", "sys",
    "subprocess", "socket", "pathlib", "shutil", "ctypes", "pickle", "marshal", "importlib",
}

BANNED_AST = (
    ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await,
    ast.With, ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom,
)

SUSPICIOUS_LITERAL_PARTS = (
    "__class__", "__mro__", "__subclasses__", "__globals__", "__builtins__", "__loader__",
    "__import__", "__dict__", "__code__", "__closure__", "__init__", "__new__",
)


class StaticAnalysisError(ValueError):
    pass


def static_check(code: str, max_chars: int = 30_000, max_nodes: int = 6000) -> list[str]:
    """Return a list of policy violations (empty means allowed)."""
    errors: list[str] = []
    if not isinstance(code, str) or not code.strip():
        return ["empty code"]
    if len(code) > max_chars:
        return [f"code too long ({len(code)} chars > {max_chars})"]
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return [f"syntax error at line {exc.lineno}: {exc.msg}"]
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        errors.append(f"too many AST nodes ({len(nodes)} > {max_nodes})")

    for node in nodes:
        if isinstance(node, BANNED_AST):
            errors.append(f"forbidden construct: {type(node).__name__} (line {getattr(node, 'lineno', '?')})")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                if node.level and node.level > 0:
                    errors.append("relative imports are forbidden")
                names = [node.module or ""]
            for name in names:
                root = name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    errors.append(f"import not allowed: {name}")
                if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                    errors.append("star imports are forbidden")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                errors.append(f"forbidden name: {node.id} (line {node.lineno})")
            if node.id.startswith("__"):
                errors.append(f"dunder name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                errors.append(f"private/dunder attribute access not allowed: .{node.attr} (line {node.lineno})")
        elif isinstance(node, (ast.FunctionDef, ast.arg)):
            name = node.name if isinstance(node, ast.FunctionDef) else node.arg
            if name.startswith("__"):
                errors.append(f"dunder identifier not allowed: {name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for part in SUSPICIOUS_LITERAL_PARTS:
                if part in node.value:
                    errors.append(f"suspicious string literal containing {part!r}")
                    break
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for err in errors:
        if err not in seen:
            seen.add(err)
            unique.append(err)
    return unique


def _is_subsequence(a: list[Any], b: list[Any]) -> bool:
    it = iter(b)
    return all(any(x == y for y in it) for x in a)


class Sandbox:
    def __init__(self, worker_path: str | Path | None = None, default_timeout: float = 4.0):
        self.worker_path = Path(worker_path) if worker_path else WORKER_PATH
        self.default_timeout = float(default_timeout)

    def run(self, code: str, function: str, cases: list[dict[str, Any]] | None = None,
            timeout: float | None = None, repeat: int = 2, check_mutation: bool = True,
            analyze: bool = True) -> dict[str, Any]:
        """Execute ``function`` from ``code`` on cases and return a result report.

        Each case: {"args": [...], "kwargs": {...}, "expected": ...}.  Returned
        report contains per-case ok/value/error, deterministic repeat values and
        mutation flag.  Expected comparison is left to the caller.
        """
        t0 = time.perf_counter()
        cases = list(cases or [])
        result: dict[str, Any] = {
            "ok": False,
            "run_ok": False,
            "static_errors": [],
            "results": [],
            "timed_out": False,
            "elapsed_s": 0.0,
            "worker_error": None,
            "setup_error": None,
            "function_found": False,
        }
        if analyze:
            errors = static_check(code)
            if errors:
                result["static_errors"] = errors
                return result
            if not isinstance(function, str) or not function.isidentifier():
                result["static_errors"] = ["invalid function name"]
                return result
        payload_cases = []
        for idx, case in enumerate(cases):
            payload_cases.append({
                "id": case.get("id", idx),
                "args": case.get("args", []),
                "kwargs": case.get("kwargs", {}),
            })
        job = {
            "code": code,
            "function": function,
            "cases": payload_cases,
            "repeat": int(repeat),
            "check_mutation": bool(check_mutation),
        }
        timeout = self.default_timeout if timeout is None else float(timeout)
        env = {
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
        }
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            with tempfile.TemporaryDirectory(prefix="omega_sbx_") as tmpdir:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", str(self.worker_path)],
                    input=json.dumps(job, ensure_ascii=True).encode("utf-8"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=tmpdir,
                    env=env,
                    timeout=timeout,
                    creationflags=creationflags,
                )
            stdout = proc.stdout.decode("utf-8", "replace").strip()
            stderr = proc.stderr.decode("utf-8", "replace").strip()
            if not stdout:
                result["worker_error"] = f"worker produced no output (rc={proc.returncode}): {stderr[-500:]}"
            else:
                try:
                    # Take the last JSON line in case anything leaked to stdout.
                    line = stdout.splitlines()[-1]
                    resp = json.loads(line)
                except Exception as exc:
                    result["worker_error"] = f"invalid worker response: {exc}: {stdout[-300:]}"
                else:
                    result["run_ok"] = bool(resp.get("ok"))
                    result["results"] = resp.get("results", [])
                    result["worker_error"] = resp.get("worker_error")
                    result["setup_error"] = resp.get("setup_error")
                    result["function_found"] = bool(resp.get("function_found"))
                    result["ok"] = bool(resp.get("ok")) and resp.get("setup_error") is None
        except subprocess.TimeoutExpired:
            result["timed_out"] = True
            result["worker_error"] = f"execution timed out after {timeout:.2f}s"
        except Exception as exc:  # pragma: no cover
            result["worker_error"] = f"sandbox failure: {type(exc).__name__}: {exc}"
        result["elapsed_s"] = round(time.perf_counter() - t0, 4)
        return result
