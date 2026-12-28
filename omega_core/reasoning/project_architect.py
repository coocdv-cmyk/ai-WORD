"""Multi-file project architect with bounded static security checks.

Generates small but runnable projects (finance/audit web app by default) and
scans them with AST/pattern checks before delivery.  The scan is static and
bounded: it catches common risky patterns, not all vulnerabilities.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from ..utils import atomic_write_text, normalize_ws, safe_name, utc_now


_HIGH = "high"
_MED = "medium"
_LOW = "low"

_SECRET_RE = re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{6,}['\"]")
_SQL_DYNAMIC_RE = re.compile(r"(?i)(execute|executemany|cursor\.execute)\(\s*(f['\"]|['\"].*['\"]\s*\+|.*%[sd])")
_JS_BAD_RE = re.compile(r"\b(eval\s*\(|new\s+Function\b|document\.write\s*\(|innerHTML\s*=)")
_HTML_INLINE_RE = re.compile(r"\son[a-z]+\s*=", re.I)
_PY_BAD_CALLS = {
    "eval": _HIGH,
    "exec": _HIGH,
    "compile": _MED,
    "os.system": _HIGH,
    "subprocess.Popen": _HIGH,
    "pickle.loads": _HIGH,
    "yaml.load": _HIGH,
}
_PY_BAD_ATTRS = {
    ("os", "system"): _HIGH,
    ("subprocess", "run"): _MED,
    ("subprocess", "Popen"): _HIGH,
    ("subprocess", "call"): _HIGH,
    ("pickle", "loads"): _HIGH,
    ("yaml", "load"): _HIGH,
}


def _write(root: Path, rel: str, text: str) -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, text)
    return rel.replace("\\", "/")


def _scan_python(path: Path, text: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [{"file": path.as_posix(), "line": int(exc.lineno or 1), "severity": _HIGH, "code": "py_syntax", "message": f"SyntaxError: {exc.msg}"}]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = None
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in _PY_BAD_CALLS:
                    findings.append({"file": path.as_posix(), "line": node.lineno, "severity": _PY_BAD_CALLS[name], "code": "py_dangerous_call", "message": f"dangerous call: {name}"})
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                key = (node.func.value.id, node.func.attr)
                if key in _PY_BAD_ATTRS:
                    # allow subprocess.run(..., shell=False) without args as medium only
                    sev = _PY_BAD_ATTRS[key]
                    if key[0] == "subprocess" and key[1] == "run":
                        for kw in node.keywords:
                            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                sev = _HIGH
                    findings.append({"file": path.as_posix(), "line": node.lineno, "severity": sev, "code": "py_dangerous_call", "message": f"dangerous call: {key[0]}.{key[1]}"})
            if isinstance(node.func, ast.Attribute) and node.func.attr == "load" and isinstance(node.func.value, ast.Name) and node.func.value.id == "yaml":
                # yaml.load without SafeLoader
                safe = any(kw.arg == "Loader" and isinstance(kw.value, ast.Attribute) and kw.value.attr in {"SafeLoader","CSafeLoader"} for kw in node.keywords)
                if not safe:
                    findings.append({"file": path.as_posix(), "line": node.lineno, "severity": _HIGH, "code": "py_yaml_unsafe_load", "message": "yaml.load without SafeLoader"})
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _SECRET_RE.search(node.value):
                findings.append({"file": path.as_posix(), "line": getattr(node, 'lineno', 1), "severity": _HIGH, "code": "secret_literal", "message": "possible hardcoded secret"})
    for i, line in enumerate(text.splitlines(), 1):
        if _SQL_DYNAMIC_RE.search(line):
            findings.append({"file": path.as_posix(), "line": i, "severity": _HIGH, "code": "sql_dynamic", "message": "possible dynamic SQL execution"})
    return findings


def _scan_js(path: Path, text: str) -> list[dict[str, Any]]:
    findings = []
    for i, line in enumerate(text.splitlines(), 1):
        if _JS_BAD_RE.search(line):
            findings.append({"file": path.as_posix(), "line": i, "severity": _HIGH, "code": "js_dangerous", "message": "dangerous JS pattern (eval/innerHTML/document.write/new Function)"})
        if _SECRET_RE.search(line):
            findings.append({"file": path.as_posix(), "line": i, "severity": _HIGH, "code": "secret_literal", "message": "possible hardcoded secret"})
    return findings


def _scan_html(path: Path, text: str) -> list[dict[str, Any]]:
    findings = []
    for i, line in enumerate(text.splitlines(), 1):
        if _HTML_INLINE_RE.search(line):
            findings.append({"file": path.asposix() if False else path.as_posix(), "line": i, "severity": _MED, "code": "html_inline_handler", "message": "inline event handler"})
    return findings


def scan_project(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    findings: list[dict[str, Any]] = []
    stats = {"files": 0, "python": 0, "js": 0, "html": 0, "other": 0}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        stats["files"] += 1
        suffix = p.suffix.lower()
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if suffix == ".py":
            stats["python"] += 1
            findings.extend(_scan_python(p.relative_to(root), text))
        elif suffix in {".js", ".mjs", ".cjs", ".ts"}:
            stats["js"] += 1
            findings.extend(_scan_js(p.relative_to(root), text))
        elif suffix in {".html", ".htm"}:
            stats["html"] += 1
            findings.extend(_scan_html(p.relative_to(root), text))
        else:
            stats["other"] += 1
            for i, line in enumerate(text.splitlines(), 1):
                if _SECRET_RE.search(line):
                    findings.append({"file": p.relative_to(root).as_posix(), "line": i, "severity": _HIGH, "code": "secret_literal", "message": "possible hardcoded secret"})
    ok = not any(f.get("severity") == _HIGH for f in findings)
    return {
        "ok": ok,
        "findings": findings,
        "stats": stats,
        "verification_kind": "static_analysis_bounded",
        "summary": {
            "high": sum(1 for f in findings if f.get("severity") == _HIGH),
            "medium": sum(1 for f in findings if f.get("severity") == _MED),
            "low": sum(1 for f in findings if f.get("severity") == _LOW),
        },
    }
