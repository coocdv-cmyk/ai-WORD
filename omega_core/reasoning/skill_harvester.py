"""Mass software-skill harvesting from stored knowledge and verified synthesis tasks.

The harvester is intentionally bounded and deterministic:

1. extract function/algorithm signatures from stored ``code_pattern``, ``skill``
   and recent ``document`` nodes (bounded document scan);
2. run the first-principles synthesizer/verifier over a bank of self-contained
   software task specifications (all problems are in the program-synthesis
   grammar, so each success is produced by :class:`ProgramSynthesizer`,
   verified in the sandbox and installed in :class:`SkillRegistry`);
3. run Hebbian homeostasis so the association matrix does not saturate.
"""

from __future__ import annotations

import re
import time
from collections import Counter, deque
from typing import Any

from ..memory.text import normalize_space

_PY_FUNC_RE = re.compile(r"(?:^|\n)\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_JS_FUNC_RE = re.compile(r"\bfunction\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_ALGORITHM_TERMS = (
    "binary search", "dynamic programming", "quicksort", "merge sort", "mergesort",
    "breadth-first search", "depth-first search", "dijkstra", "hash table",
    "linked list", "stack", "queue", "graph traversal", "backtracking", "recursion",
    "greedy", "memoization", "sorting", "searching", "convolution",
    "matrix multiplication", "gradient descent", "linear regression",
    "fast fourier transform", "sliding window", "two pointers", "union find",
)


def _task(name: str, description: str, args_names: list[str], examples: list[dict[str, Any]],
          checks: list[str] | None = None, properties: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "args_names": list(args_names),
        "examples": examples,
        "checks": list(checks or ["total", "deterministic", "pure"]),
        "properties": list(properties or []),
        "max_candidates": 1,
        "domain": "software_engineering",
        "source": "omega_skill_harvester_bank",
    }


# Verified task specifications from examples/synthesis_tasks.json, ordered so
# the fastest/most reliable skills are produced first.  All fifteen are kept
# so a failure can be skipped without dropping below ten installed skills.
DEFAULT_TASKS: list[dict[str, Any]] = [
    _task(
        "reverse_words",
        "Reverse the order of whitespace-separated words in a string, normalising whitespace",
        ["text"],
        [
            {"args": ["hello world"], "expected": "world hello"},
            {"args": ["a"], "expected": "a"},
            {"args": [""], "expected": ""},
            {"args": ["one two three"], "expected": "three two one"},
            {"args": ["a  b"], "expected": "b a"},
        ],
    ),
    _task(
        "max_two",
        "Larger of two integers.",
        ["a", "b"],
        [
            {"args": [3, 5], "expected": 5},
            {"args": [-2, -7], "expected": -2},
            {"args": [4, 4], "expected": 4},
            {"args": [0, -1], "expected": 0},
        ],
    ),
    _task(
        "reverse_string",
        "Reverse the characters of a string",
        ["text"],
        [
            {"args": ["abc"], "expected": "cba"},
            {"args": [""], "expected": ""},
            {"args": ["a"], "expected": "a"},
            {"args": ["hello world"], "expected": "dlrow olleh"},
        ],
    ),
    _task(
        "count_vowels",
        "Count ASCII vowels (a, e, i, o, u) in a string, case-insensitive",
        ["text"],
        [
            {"args": ["hello"], "expected": 2},
            {"args": ["xyz"], "expected": 0},
            {"args": ["AEIOU"], "expected": 5},
            {"args": [""], "expected": 0},
        ],
        properties=["nonnegative_output"],
    ),
    _task(
        "is_palindrome",
        "Check whether a string reads the same forwards and backwards (case-sensitive).",
        ["text"],
        [
            {"args": ["racecar"], "expected": True},
            {"args": ["abba"], "expected": True},
            {"args": ["abc"], "expected": False},
            {"args": [""], "expected": True},
            {"args": ["a"], "expected": True},
        ],
    ),
    _task(
        "filter_map_pos_even_sq",
        "Square the strictly positive even integers of a list, dropping all other values, sorted ascending.",
        ["x"],
        [
            {"args": [[-4, -2, 0, 2, 3, 4]], "expected": [4, 16]},
            {"args": [[1, 3]], "expected": []},
            {"args": [[]], "expected": []},
            {"args": [[8, 2, 6, -4, 0]], "expected": [4, 36, 64]},
        ],
        properties=["sorted", "nonnegative_output"],
    ),
    _task(
        "unique_evens",
        "Distinct even integers from a list, sorted ascending.",
        ["x"],
        [
            {"args": [[2, 2, 4, 5, 6, 4]], "expected": [2, 4, 6]},
            {"args": [[1, 3]], "expected": []},
            {"args": [[]], "expected": []},
            {"args": [[-2, 0, -2, 3, 0]], "expected": [-2, 0]},
        ],
        properties=["sorted", "idempotent"],
    ),
    _task(
        "filter_even_sorted",
        "Keep even integers from a list and sort them in ascending order (duplicates kept).",
        ["x"],
        [
            {"args": [[5, 2, 8, 3, 2]], "expected": [2, 2, 8]},
            {"args": [[1, 3]], "expected": []},
            {"args": [[-4, -1, 6, 0]], "expected": [-4, 0, 6]},
            {"args": [[]], "expected": []},
        ],
        properties=["sorted", "idempotent"],
    ),
    _task(
        "prefix_sums",
        "Running cumulative sums of a list of numbers.",
        ["x"],
        [
            {"args": [[1, 2, 3]], "expected": [1, 3, 6]},
            {"args": [[5]], "expected": [5]},
            {"args": [[]], "expected": []},
            {"args": [[-1, 1, -1]], "expected": [-1, 0, -1]},
        ],
    ),
    _task(
        "sum_even_squares",
        "Sum of squares of the even numbers in a list of integers.",
        ["x"],
        [
            {"args": [[2, 4, 6]], "expected": 56},
            {"args": [[1, 3, 5]], "expected": 0},
            {"args": [[-2, 0, 2, 3]], "expected": 8},
            {"args": [[]], "expected": 0},
        ],
        properties=["nonnegative_output"],
    ),
    _task(
        "sum_positive_squares",
        "Sum of squares of the strictly positive numbers in a list of integers.",
        ["x"],
        [
            {"args": [[1, 2, 3]], "expected": 14},
            {"args": [[-1, -2]], "expected": 0},
            {"args": [[0, 4]], "expected": 16},
            {"args": [[-3, 2, 5]], "expected": 29},
        ],
        properties=["nonnegative_output"],
    ),
    _task(
        "count_positive_even",
        "Count how many strictly positive even integers a list contains.",
        ["x"],
        [
            {"args": [[2, 4, 5, -2, 0]], "expected": 2},
            {"args": [[1, 3]], "expected": 0},
            {"args": [[0, 0]], "expected": 0},
            {"args": [[-1]], "expected": 0},
            {"args": [[6, 8, 10, 7]], "expected": 3},
        ],
        properties=["nonnegative_output"],
    ),
    _task(
        "sq_plus_one",
        "Square an integer and add one.",
        ["x"],
        [
            {"args": [3], "expected": 10},
            {"args": [0], "expected": 1},
            {"args": [-2], "expected": 5},
            {"args": [5], "expected": 26},
        ],
        properties=["nonnegative_output"],
    ),
    _task(
        "digits_sum",
        "Sum of the decimal digits of an integer's absolute value.",
        ["n"],
        [
            {"args": [123], "expected": 6},
            {"args": [0], "expected": 0},
            {"args": [999], "expected": 27},
            {"args": [10], "expected": 1},
        ],
        properties=["nonnegative_output"],
    ),
    _task(
        "factorial",
        "Factorial of a non-negative integer.",
        ["n"],
        [
            {"args": [0], "expected": 1},
            {"args": [1], "expected": 1},
            {"args": [5], "expected": 120},
            {"args": [10], "expected": 3628800},
        ],
        checks=["deterministic", "pure"],
        properties=["nonnegative_output"],
    ),
]


def extract_knowledge(engine: Any, *, max_docs: int = 250) -> dict[str, Any]:
    """Bounded extraction of function names and algorithm mentions from memory."""
    hg = getattr(engine, "hg", None) or getattr(engine, "hypergraph", None)
    nodes = getattr(hg, "nodes", {}) if hg is not None else {}
    functions: set[str] = set()
    algorithms: set[str] = set()
    languages: Counter[str] = Counter()
    code_patterns = 0
    skill_nodes = 0
    recent_docs: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_docs)))

    def scan_text(text: str) -> None:
        if not text:
            return
        low = text.lower()
        for term in _ALGORITHM_TERMS:
            if term in low:
                algorithms.add(term)

    for node in nodes.values():
        kind = node.get("kind")
        data = node.get("data") or {}
        if kind == "code_pattern":
            code_patterns += 1
            lang = normalize_space(str(data.get("language") or "")).lower()
            if lang:
                languages[lang] += 1
            code = str(data.get("code") or "")
            for match in _PY_FUNC_RE.finditer(code):
                functions.add(match.group(1))
            for match in _JS_FUNC_RE.finditer(code):
                functions.add(match.group(1))
            name = str(data.get("name") or node.get("label") or "").strip()
            scan_text(
                f"{name} {data.get('description', '')} {data.get('summary', '')} {code[:4000]}"
            )
        elif kind == "skill":
            skill_nodes += 1
            name = str(data.get("name") or node.get("label") or "").strip()
            if name.startswith("skill:"):
                name = name.split(":", 1)[1]
            if name and name.isidentifier():
                functions.add(name)
            code = str(data.get("code") or "")
            for match in _PY_FUNC_RE.finditer(code):
                functions.add(match.group(1))
            scan_text(f"{name} {data.get('description', '')} {data.get('summary', '')} {code[:4000]}")
        elif kind == "document":
            recent_docs.append(node)

    docs_scanned = 0
    for doc in recent_docs:
        data = doc.get("data") or {}
        title = str(data.get("title") or doc.get("label") or "")
        text = str(data.get("text") or "")
        docs_scanned += 1
        snippet = text[:6000]
        for match in _PY_FUNC_RE.finditer(snippet):
            functions.add(match.group(1))
        for match in _JS_FUNC_RE.finditer(snippet):
            functions.add(match.group(1))
        scan_text(title + " " + snippet)

    return {
        "functions": sorted(functions)[:80],
        "algorithms": sorted(algorithms)[:80],
        "code_patterns": code_patterns,
        "skills": skill_nodes,
        "documents_scanned": docs_scanned,
        "languages": dict(languages.most_common()),
    }


def harvest_skills(engine: Any, *, limit: int = 12, timeout: float = 3.0,
                   max_probes: int = 6, tasks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Synthesize, verify and install software skills from the task bank."""
    t0 = time.perf_counter()
    limit = max(1, int(limit))
    extracted = extract_knowledge(engine)
    bank = list(tasks or DEFAULT_TASKS)
    installed: list[str] = []
    available: list[str] = []
    attempted: list[str] = []
    failed: list[dict[str, Any]] = []
    skipped_existing: list[str] = []
    results: list[dict[str, Any]] = []

    skills = engine.skills
    for source_spec in bank:
        if len(installed) >= limit:
            break
        spec = dict(source_spec)
        spec["max_candidates"] = 1
        name = str(spec.get("name") or "")
        if not name:
            continue
        if skills.get(name) is not None:
            skipped_existing.append(name)
            available.append(name)
            continue
        attempted.append(name)
        try:
            result = engine.first_principles.invent(
                spec, register=True, timeout=float(timeout), max_probes=int(max_probes),
            )
        except Exception as exc:  # noqa: BLE001
            failed.append({"name": name, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            continue
        if result.get("status") == "success" and result.get("skill"):
            installed.append(name)
            available.append(name)
            results.append({"name": name, "elapsed_s": result.get("elapsed_s"), "status": "success"})
        else:
            failed.append({
                "name": name,
                "status": result.get("status"),
                "notes": list(result.get("notes") or [])[-3:],
            })

    try:
        homeostasis = engine.hebbian.homeostasis()
    except Exception as exc:  # noqa: BLE001
        homeostasis = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    target_min = min(limit, 10)
    ok = len(available) >= target_min
    upstream = list(installed)
    return {
        "ok": bool(ok),
        "installed": upstream,
        "skills": upstream,
        "new_skills": upstream,
        "skills_installed": upstream,
        "available_skills": available,
        "count": len(installed),
        "available_count": len(available),
        "attempted": attempted,
        "attempted_count": len(attempted),
        "failed": failed,
        "skipped_existing": skipped_existing,
        "results": results,
        "extracted": extracted,
        "homeostasis": homeostasis,
        "limit": limit,
        "target_min": target_min,
        "task_bank": [str(t.get("name") or "") for t in bank],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# Convenience alias used by some callers/experiments.
extract_software_knowledge = extract_knowledge
