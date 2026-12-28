"""Isolated-ish Python worker used by Omega Sandbox.

Run as: python -I -S sandbox_worker.py
Reads one JSON job from stdin, writes one JSON response to stdout.

Defence in depth:
  * parent performs AST validation and runs this file in a clean subprocess;
  * this worker installs a restricted builtins table and import hook;
  * stdout/stderr from candidate code are captured so they cannot corrupt IPC.
This is process-level containment suitable for locally generated candidate
programs.  It is NOT a hardened OS sandbox against hostile native code.
"""

from __future__ import annotations

import builtins as _builtins
import copy
import io
import json
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout

sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

ALLOWED_MODULES = {
    "math", "cmath", "itertools", "functools", "collections", "heapq", "bisect",
    "fractions", "decimal", "statistics", "operator", "re", "string", "typing",
    "random", "numbers",
}
_ALLOWED_IMPORTS = {name: _builtins.__import__(name) for name in ALLOWED_MODULES}

_SAFE_NAMES = [
    "abs", "all", "any", "bin", "bool", "callable", "chr", "complex", "dict", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "hash", "hex", "int", "isinstance",
    "issubclass", "iter", "len", "list", "map", "max", "min", "next", "oct", "ord", "pow",
    "print", "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "zip", "Exception", "ArithmeticError", "AssertionError", "AttributeError",
    "IndexError", "KeyError", "LookupError", "NotImplementedError", "OverflowError",
    "RecursionError", "RuntimeError", "StopIteration", "TypeError", "ValueError",
    "ZeroDivisionError", "True", "False", "None",
]


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if level != 0:
        raise ImportError("relative imports are not allowed")
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"module '{name}' is not allowed in the sandbox")
    # Only whitelisted pure-Python / stdlib computational modules exist above.
    return _ALLOWED_IMPORTS[root]


_SAFE_BUILTINS = {name: getattr(_builtins, name) for name in _SAFE_NAMES}
_SAFE_BUILTINS["__import__"] = _safe_import

MAX_STR = 200_000
MAX_SEQ = 20_000
MAX_DEPTH = 20


def _encode_value(value, depth: int = 0):
    if depth > MAX_DEPTH:
        raise ValueError("result nesting too deep")
    if value is None or isinstance(value, (bool, str)):
        if isinstance(value, str) and len(value) > MAX_STR:
            raise ValueError("string result too large")
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value.bit_length() > 200_000:
            raise ValueError("integer result too large")
        return value
    if isinstance(value, float):
        if value != value:
            return {"__special__": "nan"}
        if value == float("inf"):
            return {"__special__": "inf"}
        if value == float("-inf"):
            return {"__special__": "-inf"}
        return value
    if isinstance(value, complex):
        return {"__complex__": [_encode_value(value.real, depth + 1), _encode_value(value.imag, depth + 1)]}
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_SEQ:
            raise ValueError("sequence result too large")
        return [_encode_value(v, depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        if len(value) > MAX_SEQ:
            raise ValueError("set result too large")
        vals = [_encode_value(v, depth + 1) for v in value]
        try:
            vals.sort(key=lambda v: json.dumps(v, sort_keys=True))
        except Exception:
            pass
        return vals
    if isinstance(value, dict):
        if len(value) > MAX_SEQ:
            raise ValueError("mapping result too large")
        return {str(k): _encode_value(v, depth + 1) for k, v in value.items()}
    if isinstance(value, range):
        return list(value) if len(value) <= MAX_SEQ else {"__range__": [value.start, value.stop, value.step]}
    raise TypeError(f"unsupported result type: {type(value).__name__}")


def _run_case(func, case, repeat, check_mutation):
    args = copy.deepcopy(case.get("args", []))
    kwargs = copy.deepcopy(case.get("kwargs", {}))
    before = None
    if check_mutation:
        try:
            before = (_encode_value(args), _encode_value(kwargs))
        except Exception:
            before = None
    outputs = []
    error = None
    error_type = None
    t0 = time.perf_counter()
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for _ in range(max(1, int(repeat))):
                res = func(*args, **kwargs)
                outputs.append(_encode_value(res))
    except BaseException as exc:  # noqa: BLE001 - contain candidate failures
        error_type = type(exc).__name__
        error = f"{error_type}: {exc}"[:600]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mutated = False
    if check_mutation and before is not None:
        try:
            after = (_encode_value(args), _encode_value(kwargs))
            mutated = after != before
        except Exception:
            mutated = False
    return {
        "id": case.get("id"),
        "ok": error is None,
        "value": outputs[-1] if outputs else None,
        "repeat_values": outputs,
        "error": error,
        "error_type": error_type,
        "mutated": mutated,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def main() -> None:
    try:
        job = json.loads(sys.stdin.read())
    except Exception as exc:  # pragma: no cover
        print(json.dumps({"ok": False, "worker_error": f"bad job: {exc}"}, ensure_ascii=True))
        return
    response = {"ok": False, "results": [], "worker_error": None, "setup_error": None, "function_found": False}
    try:
        env = {"__builtins__": dict(_SAFE_BUILTINS), "__name__": "__omega_candidate__"}
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            exec(compile(job["code"], "<candidate>", "exec"), env, env)
        func = env.get(job["function"])
        if not callable(func):
            response["setup_error"] = f"function '{job['function']}' not found or not callable"
            print(json.dumps(response, ensure_ascii=True))
            return
        response["function_found"] = True
        repeat = int(job.get("repeat", 2))
        check_mutation = bool(job.get("check_mutation", True))
        for case in job.get("cases", []):
            response["results"].append(_run_case(func, case, repeat, check_mutation))
        response["ok"] = True
    except BaseException as exc:  # noqa: BLE001
        response["setup_error"] = f"{type(exc).__name__}: {exc}"[:1000]
        response["traceback"] = traceback.format_exc()[-2000:]
    print(json.dumps(response, ensure_ascii=True))


if __name__ == "__main__":
    main()
