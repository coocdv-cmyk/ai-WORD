"""Tests for the static policy gate, sandboxed worker and bounded verifier."""

from __future__ import annotations

import pytest

from omega_core.reasoning.sandbox import Sandbox, static_check
from omega_core.reasoning.verifier import Verifier, generate_probes


@pytest.fixture(scope="module")
def sandbox():
    return Sandbox(default_timeout=5.0)


def test_static_check_allows_pure_programs_and_rejects_unsafe_ones():
    good = "import math\n\ndef f(x):\n    return math.floor(x) + 1\n"
    assert static_check(good) == []
    bad_cases = {
        "empty": "   ",
        "syntax": "def f(x):\n    return (x + 1\n",
        "import_os": "import os\n\ndef f(x):\n    return x\n",
        "import_pathlib": "from pathlib import Path\n\ndef f(x):\n    return x\n",
        "star_import": "from math import *\n\ndef f(x):\n    return x\n",
        "open": "def f(x):\n    return open(x).read()\n",
        "eval": "def f(x):\n    return eval(x)\n",
        "dunder_attr": "def f(x):\n    return x.__class__\n",
        "dunder_name": "def f(x):\n    return __import__('os')\n",
        "class": "class A:\n    pass\n\ndef f(x):\n    return x\n",
        "with": "def f(x):\n    with x:\n        return 1\n",
        "private_attr": "def f(x):\n    return x._secret\n",
        "suspicious_string": "def f(x):\n    return '__class__'\n",
    }
    for label, code in bad_cases.items():
        assert static_check(code), f"expected rejection for {label}"


def test_sandbox_executes_and_detects_errors_and_missing_function(sandbox):
    code = "def add(a, b=0):\n    return a + b\n"
    rep = sandbox.run(code, "add", [{"args": [2, 3]}, {"args": [4], "kwargs": {"b": 5}}], repeat=2)
    assert rep["ok"] and rep["run_ok"] and rep["function_found"]
    assert [r["value"] for r in rep["results"]] == [5, 9]
    assert rep["results"][0]["repeat_values"] == [5, 5]
    assert rep["results"][0]["mutated"] is False
    assert rep["timed_out"] is False and rep["static_errors"] == []

    missing = sandbox.run("def other(x):\n    return x\n", "add", [{"args": [1]}])
    assert missing["ok"] is False and missing["setup_error"]

    rejected = sandbox.run("import os\ndef f(x):\n    return x\n", "f", [{"args": [1]}])
    assert rejected["ok"] is False and rejected["static_errors"]

    raising = sandbox.run("def f(x):\n    return 10 // x\n", "f", [{"args": [2]}, {"args": [0]}], repeat=1)
    assert raising["ok"] is True  # the harness ran; the candidate raised
    assert raising["results"][0]["ok"] is True and raising["results"][0]["value"] == 5
    assert raising["results"][1]["ok"] is False
    assert raising["results"][1]["error_type"] == "ZeroDivisionError"

    # Results are normalised to JSON-friendly values.
    shaped = sandbox.run(
        "def shapes(x):\n    return (x, [x, x + 1], {'v': x})\n", "shapes",
        [{"args": [3]}], repeat=1,
    )
    assert shaped["results"][0]["value"] == [3, [3, 4], {"v": 3}]

    mutated = sandbox.run("def f(x):\n    x.append(1)\n    return x\n", "f", [{"args": [[2]]}], repeat=1)
    assert mutated["results"][0]["mutated"] is True


def test_sandbox_timeout_kills_runaway_code(sandbox):
    code = "def spin(x):\n    while True:\n        pass\n"
    rep = sandbox.run(code, "spin", [{"args": [1]}], timeout=0.5, repeat=1)
    assert rep["timed_out"] is True
    assert rep["ok"] is False
    assert "timed out" in (rep["worker_error"] or "")


def test_generate_probes_preserves_types_and_skips_examples():
    examples = [{"args": [[1, 2], 3], "expected": 0}, {"args": [[4], 0], "expected": 0}]
    probes = generate_probes(examples, limit=8)
    assert 1 <= len(probes) <= 8
    seen = {repr(ex["args"]) for ex in examples}
    for args in probes:
        assert len(args) == 2
        assert isinstance(args[0], list) and all(isinstance(v, int) for v in args[0])
        assert isinstance(args[1], int)
        assert repr(args) not in seen
    assert generate_probes([], limit=5) == []
    assert generate_probes(examples, limit=1) == probes[:1]


def test_verifier_accepts_correct_program_with_bounded_verification(sandbox):
    verifier = Verifier(sandbox)
    code = "def double_pos(x):\n    return [v * 2 for v in x if v > 0]\n"
    examples = [
        {"args": [[1, -2, 3]], "expected": [2, 6]},
        {"args": [[0]], "expected": []},
        {"args": [[-1, -2]], "expected": []},
    ]
    rep = verifier.verify(code, "double_pos", examples, checks=["total", "deterministic", "pure"],
                          properties=["nonnegative_output"], max_probes=8)
    assert rep["passed"] is True
    assert rep["score"] == 1.0
    assert rep["verification_kind"] == "bounded_examples_plus_adversarial_probes"
    assert rep["examples"]["passed"] == 3 and rep["examples"]["total"] == 3
    assert rep["checks"]["total"]["passed"] and rep["checks"]["deterministic"]["passed"]
    assert rep["checks"]["pure"]["passed"]
    assert rep["properties"]["nonnegative_output"]["passed"] is True
    assert rep["probes"] and all(p["ok"] for p in rep["probes"])
    assert any("bounded verification" in w for w in rep["warnings"])
    assert rep["static_errors"] == []


def test_verifier_rejects_wrong_impure_and_unstable_programs(sandbox):
    verifier = Verifier(sandbox)
    wrong = verifier.verify(
        "def f(x):\n    return [v * 2 for v in x if v >= 0]\n", "f",
        [{"args": [[1, -2, 3]], "expected": [2, 6]}, {"args": [[0]], "expected": []},
         {"args": [[-1]], "expected": []}],
    )
    assert wrong["passed"] is False
    assert wrong["examples"]["failures"]
    assert wrong["score"] < 1.0

    impure = verifier.verify(
        "def f(x):\n    x.append(1)\n    return x\n", "f",
        [{"args": [[2]], "expected": [2, 1]}, {"args": [[]], "expected": [1]},
         {"args": [[5, 6]], "expected": [5, 6, 1]}],
        checks=["pure"],
    )
    assert impure["passed"] is False
    assert impure["checks"]["pure"]["passed"] is False

    unstable = verifier.verify(
        "counter = [0]\n\ndef f(x):\n    counter[0] += 1\n    return x + counter[0]\n", "f",
        [{"args": [1], "expected": 2}],
        checks=["deterministic"], max_probes=2,
    )
    assert unstable["passed"] is False
    assert unstable["checks"]["deterministic"]["passed"] is False

    unsorted = verifier.verify(
        "def f(x):\n    return list(reversed(sorted(x)))\n", "f",
        [{"args": [[3, 1, 2]], "expected": [3, 2, 1]}],
        properties=["sorted"], max_probes=4,
    )
    assert unsorted["passed"] is False
    assert unsorted["properties"]["sorted"]["passed"] is False


def test_determinism_check_ignores_domain_errors_that_total_reports(sandbox):
    """Regression: a deterministic partial function must only fail the 'total' check."""
    verifier = Verifier(sandbox)
    code = "def f(x):\n    return 10 // x\n"
    examples = [{"args": [2], "expected": 5}, {"args": [5], "expected": 2}, {"args": [1], "expected": 10}]

    partial = verifier.verify(code, "f", examples, checks=["total", "deterministic", "pure"], max_probes=6)
    assert partial["passed"] is False
    assert partial["checks"]["total"]["passed"] is False
    assert partial["checks"]["deterministic"]["passed"] is True
    assert partial["checks"]["pure"]["passed"] is True

    no_total = verifier.verify(code, "f", examples, checks=["deterministic", "pure"], max_probes=6)
    assert no_total["passed"] is True
    assert no_total["checks"]["deterministic"]["passed"] is True


def test_verifier_static_gate_and_input_validation(sandbox):
    verifier = Verifier(sandbox)
    examples = [{"args": [1], "expected": 2}]
    rejected = verifier.verify("import os\n\ndef f(x):\n    return x + 1\n", "f", examples)
    assert rejected["passed"] is False and rejected["static_errors"]
    bad_check = verifier.verify("def f(x):\n    return x + 1\n", "f", examples, checks=["magical"])
    assert bad_check["passed"] is False and "unknown checks" in bad_check["static_errors"][0]
    bad_prop = verifier.verify("def f(x):\n    return x + 1\n", "f", examples, properties=["magical"])
    assert bad_prop["passed"] is False and "unknown properties" in bad_prop["static_errors"][0]
    no_examples = verifier.verify("def f(x):\n    return x + 1\n", "f", [])
    assert no_examples["passed"] is False and "no examples" in no_examples["static_errors"][0]

    abs_task = {
        "name": "absval",
        "examples": [{"args": [-3], "expected": 3}, {"args": [4], "expected": 4}, {"args": [0], "expected": 0}],
        "checks": ["total", "deterministic", "pure"],
        "properties": ["nonnegative_output"],
    }
    ok = verifier.verify_task(abs_task, "def absval(x):\n    return abs(x)\n", max_probes=6)
    assert ok["passed"] is True
    assert ok["properties"]["nonnegative_output"]["passed"] is True

    # x + 1 is not always nonnegative: the declared invariant must fail on negative probes.
    inc_task = {
        **abs_task,
        "name": "inc",
        "examples": [{"args": [1], "expected": 2}, {"args": [5], "expected": 6}, {"args": [0], "expected": 1}],
    }
    bad = verifier.verify_task(inc_task, "def inc(x):\n    return x + 1\n", max_probes=6)
    assert bad["passed"] is False
    assert bad["properties"]["nonnegative_output"]["passed"] is False
