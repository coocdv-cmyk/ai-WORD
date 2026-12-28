"""Adversarial verifier: sandboxed examples, type probes, invariants and critique.

Verification here is *bounded*: executable examples, generated edge-case probes,
determinism/mutation checks and optional declared invariants.  It is not an
unbounded formal proof of correctness, and reports say so explicitly.
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any

from .sandbox import Sandbox, static_check
from .synthesizer import values_equal

DEFAULT_CHECKS = ["total", "deterministic", "pure"]
ALLOWED_PROPERTIES = {"sorted", "permutation", "idempotent", "nonnegative_output"}


def _json_key(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=repr)
    except Exception:
        return repr(obj)


def _sample_values_for_arg(value: Any, max_items: int = 10) -> list[Any]:
    """Generate same-type edge values from one observed argument."""
    if isinstance(value, bool):
        return [True, False]
    if isinstance(value, int):
        return [0, 1, -1, 2, 7, 10, -5, 100]
    if isinstance(value, float):
        return [0.0, 1.0, -1.0, 2.5, -3.5, 0.1, 100.0]
    if isinstance(value, str):
        return ["", "a", "abc", "racecar", "Hello World 123", "  spaced  ", "العلم نور", "a1b2c3"]
    if isinstance(value, list):
        if not value:
            return [[], [0], [1, 2, 3], [-1, 0, 1], [2, 2, 2], ["a", "b"]]
        elts = value
        if all(isinstance(v, bool) for v in elts):
            return [[], [True], [True, False], [False, False, True]]
        if all(isinstance(v, int) and not isinstance(v, bool) for v in elts):
            vals = [[], [0], [1], [-1], [1, 2, 3, 4, 5], [5, 5, 5, 5], [-3, -2, -1, 0, 1, 2, 3],
                    [2, 4, 6, 8], [1, 3, 5], [10, -10, 0]]
            vals.append(list(reversed(elts))[:50])
            return vals[:max_items]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in elts):
            vals = [[], [0], [1], [-1], [1, 2, 3, 4, 5], [2.5, -1.5, 0.0], [-3, -2, -1, 0, 1, 2, 3],
                    [0.5, 1.5, 2.5]]
            vals.append(list(reversed(elts))[:50])
            return vals[:max_items]
        if all(isinstance(v, str) for v in elts):
            return [[], [""], ["a"], ["b", "a", "c"], ["aa", "b", "ccc"], ["x", "x", "y"], list(reversed(elts))[:30]]
        return [[], list(reversed(value))[:20], value[:20]]
    return [value]


def generate_probes(examples: list[dict[str, Any]], limit: int = 16) -> list[list[Any]]:
    """Deterministic adversarial edge probes, preserving argument types."""
    if not examples:
        return []
    arity = len(examples[0]["args"])
    per_arg: list[list[Any]] = []
    for pos in range(arity):
        seen: set[str] = set()
        values: list[Any] = []
        for ex in examples:
            for cand in _sample_values_for_arg(ex["args"][pos]):
                key = _json_key(cand)
                if key not in seen:
                    seen.add(key)
                    values.append(cand)
        # Respect max arity combinations: trim each arg's list.
        cap = 10 if arity == 1 else (5 if arity == 2 else 3)
        per_arg.append(values[:cap])
    combos: list[list[Any]] = []
    if arity == 1:
        combos = [[v] for v in per_arg[0]]
    elif arity == 2:
        # Bias toward varying one argument at a time, plus some corners.
        a_vals, b_vals = per_arg
        base = [ex["args"] for ex in examples[:2]]
        seeds = base[:1] + [[a_vals[-1], b_vals[0]], [a_vals[0], b_vals[-1]]]
        for a in a_vals:
            for b in b_vals:
                if len(combos) >= limit * 2:
                    break
                combos.append([a, b])
        combos = seeds + combos
    else:
        # Cartesian product limited to the first few values of each argument.
        combos = [[]]
        for vals in per_arg:
            combos = [c + [v] for c in combos for v in vals[:2]]
    example_keys = {_json_key(ex["args"]) for ex in examples}
    out: list[list[Any]] = []
    seen: set[str] = set()
    for args in combos:
        key = _json_key(args)
        if key in seen or key in example_keys:
            continue
        seen.add(key)
        out.append(args)
        if len(out) >= limit:
            break
    return out


def _check_property_values(prop: str, pairs: list[tuple[list[Any], Any]], function: str, code: str,
                           sandbox: Sandbox, timeout: float) -> dict[str, Any]:
    errors: list[str] = []
    tested = 0
    if prop == "idempotent":
        outputs: list[Any] = []
        seen: set[str] = set()
        for _, out in pairs:
            key = _json_key(out)
            if key not in seen:
                seen.add(key)
                outputs.append(out)
        if not outputs:
            return {"passed": True, "tested": 0, "errors": []}
        cases = [{"id": i, "args": [out]} for i, out in enumerate(outputs[:8])]
        rep = sandbox.run(code, function, cases, timeout=timeout, repeat=1, check_mutation=False)
        if not rep["ok"]:
            detail = rep.get("worker_error") or rep.get("setup_error") or "; ".join(rep.get("static_errors") or []) or "execution failed"
            return {"passed": False, "tested": len(cases), "errors": [detail]}
        for i, res in enumerate(rep["results"]):
            tested += 1
            if not res["ok"]:
                errors.append(f"f(f({outputs[i]!r})) raised {res.get('error')}")
            elif not values_equal(res["value"], outputs[i]):
                errors.append(f"not idempotent: f(f(x))={res['value']!r} != f(x)={outputs[i]!r}")
                if len(errors) >= 4:
                    break
        return {"passed": not errors, "tested": tested, "errors": errors}

    for args, out in pairs:
        tested += 1
        if prop == "sorted":
            if not isinstance(out, list):
                errors.append(f"expected list output for 'sorted', got {type(out).__name__}")
                break
            if any(isinstance(v, bool) or not isinstance(v, (int, float, str)) for v in out):
                errors.append("'sorted' requires a list of numbers or strings")
                break
            if any(out[i] > out[i + 1] for i in range(len(out) - 1)):
                errors.append(f"output is not sorted for args={args!r}: {out!r}")
        elif prop == "permutation":
            if not isinstance(out, list) or not args or not isinstance(args[0], list):
                errors.append("'permutation' requires a list argument and a list output")
                break
            try:
                same = values_equal(sorted(out), sorted(args[0]))
            except Exception:
                same = False
            if not same:
                errors.append(f"output is not a permutation of the input for args={args!r}")
        elif prop == "nonnegative_output":
            vals = out if isinstance(out, list) else [out]
            if not vals or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
                if not vals and isinstance(out, list):
                    continue
                errors.append(f"non-numeric output for 'nonnegative_output': {out!r}")
                break
            if any(v < 0 for v in vals):
                errors.append(f"negative output for args={args!r}: {out!r}")
        if len(errors) >= 4:
            break
    return {"passed": not errors, "tested": tested, "errors": errors}


class Verifier:
    def __init__(self, sandbox: Sandbox | None = None):
        self.sandbox = sandbox or Sandbox()

    def verify(self, code: str, function: str, examples: list[dict[str, Any]],
               checks: list[str] | None = None, properties: list[str] | None = None,
               timeout: float = 5.0, max_probes: int = 16) -> dict[str, Any]:
        t0 = time.perf_counter()
        checks = list(dict.fromkeys(checks if checks is not None else DEFAULT_CHECKS))
        properties = list(dict.fromkeys(properties or []))
        report: dict[str, Any] = {
            "passed": False,
            "function": function,
            "static_errors": [],
            "examples": {"total": len(examples), "passed": 0, "failures": []},
            "checks": {c: {"passed": True, "errors": []} for c in checks},
            "properties": {p: {"passed": True, "tested": 0, "errors": []} for p in properties},
            "probes": [],
            "warnings": [],
            "critique": [],
            "score": 0.0,
            "timed_out": False,
            "elapsed_s": 0.0,
            "verification_kind": "bounded_examples_plus_adversarial_probes",
        }
        allowed_checks = {"total", "deterministic", "pure"}
        bad_checks = [c for c in checks if c not in allowed_checks]
        if bad_checks:
            report["static_errors"] = [f"unknown checks: {bad_checks}"]
            return report
        bad_props = [p for p in properties if p not in ALLOWED_PROPERTIES]
        if bad_props:
            report["static_errors"] = [f"unknown properties: {bad_props}"]
            return report
        if not examples:
            report["static_errors"] = ["no examples supplied"]
            return report

        # 1. Static policy gate before any execution.
        static_errors = static_check(code)
        if static_errors:
            report["static_errors"] = static_errors
            report["critique"].append("Candidate rejected by static sandbox policy.")
            return report

        # 2. Execute the provided examples inside the sandbox.
        example_cases = [{"id": i, "args": copy.deepcopy(ex["args"]), "expected": ex.get("expected")}
                         for i, ex in enumerate(examples)]
        rep = self.sandbox.run(code, function, example_cases, timeout=timeout, repeat=2, check_mutation=True)
        if not rep["ok"]:
            report["static_errors"] = rep.get("static_errors") or []
            if rep.get("setup_error"):
                report["static_errors"].append(rep["setup_error"])
            if rep.get("timed_out"):
                report["timed_out"] = True
                report["static_errors"].append(rep.get("worker_error") or "timed out")
            report["static_errors"].append(rep.get("worker_error") or "")
            report["static_errors"] = [e for e in report["static_errors"] if e]
            report["critique"].append("Candidate failed to load or execute in the sandbox.")
            report["elapsed_s"] = round(time.perf_counter() - t0, 4)
            return report

        ex_pass = 0
        det_ok = True
        pure_ok = True
        for i, res in enumerate(rep["results"]):
            expected = examples[i].get("expected")
            if not res["ok"]:
                report["examples"]["failures"].append({
                    "index": i, "args": examples[i]["args"], "error": res.get("error"),
                    "expected": expected,
                })
            elif not values_equal(res["value"], expected):
                report["examples"]["failures"].append({
                    "index": i, "args": examples[i]["args"], "expected": expected, "got": res["value"],
                })
            else:
                ex_pass += 1
            # Determinism is only observable for calls that returned; domain errors are
            # the business of the 'total' check, not of 'deterministic'.
            if res.get("ok"):
                vals = res.get("repeat_values") or []
                if len(vals) < 2 or not all(values_equal(v, vals[-1]) for v in vals[:-1]):
                    det_ok = False
            if res.get("mutated"):
                pure_ok = False
        report["examples"]["passed"] = ex_pass
        if ex_pass < len(examples):
            report["critique"].append(f"{len(examples) - ex_pass} example(s) failed.")
        if not det_ok and "deterministic" in report["checks"]:
            report["checks"]["deterministic"]["passed"] = False
            report["checks"]["deterministic"]["errors"].append("non-deterministic output across repeated calls on examples")
        if not pure_ok and "pure" in report["checks"]:
            report["checks"]["pure"]["passed"] = False
            report["checks"]["pure"]["errors"].append("function mutated its input arguments")

        # 3. Adversarial probes (only meaningful once examples pass).
        probe_pairs: list[tuple[list[Any], Any]] = []  # valid outputs (+ example outputs)
        if ex_pass == len(examples):
            probe_args = generate_probes(examples, limit=max_probes)
            if probe_args:
                probe_cases = [{"id": i, "args": a} for i, a in enumerate(probe_args)]
                prep = self.sandbox.run(code, function, probe_cases, timeout=timeout, repeat=2, check_mutation=True)
                report["timed_out"] = bool(report["timed_out"] or prep.get("timed_out"))
                if not prep["ok"]:
                    err = prep.get("worker_error") or prep.get("setup_error") or "probe batch failed"
                    if prep.get("static_errors"):
                        err = "; ".join(prep["static_errors"])
                    if "total" in report["checks"]:
                        report["checks"]["total"]["errors"].append(f"probe execution failed: {err}")
                        report["checks"]["total"]["passed"] = False
                    report["critique"].append(f"Adversarial probe execution failed or timed out: {err}")
                else:
                    for pidx, res in enumerate(prep["results"]):
                        args = probe_args[pidx]
                        entry = {
                            "args": args, "ok": bool(res["ok"]), "error": res.get("error"),
                            "value": res.get("value"), "mutated": bool(res.get("mutated")),
                        }
                        report["probes"].append(entry)
                        if res["ok"]:
                            probe_pairs.append((args, res["value"]))
                        else:
                            if "total" in report["checks"]:
                                report["checks"]["total"]["passed"] = False
                                if len(report["checks"]["total"]["errors"]) < 5:
                                    report["checks"]["total"]["errors"].append(
                                        f"error on probe args={args!r}: {res.get('error')}")
                        vals = res.get("repeat_values") or []
                        if "deterministic" in report["checks"] and res.get("ok") and (
                                len(vals) < 2 or not all(values_equal(v, vals[-1]) for v in vals[:-1])):
                            report["checks"]["deterministic"]["passed"] = False
                            if len(report["checks"]["deterministic"]["errors"]) < 3:
                                report["checks"]["deterministic"]["errors"].append(f"non-deterministic on args={args!r}")
                        if "pure" in report["checks"] and res.get("mutated"):
                            report["checks"]["pure"]["passed"] = False
                            if len(report["checks"]["pure"]["errors"]) < 3:
                                report["checks"]["pure"]["errors"].append(f"mutated input on args={args!r}")
            # Include example pairs for invariant checking (only when they passed).
            for ex in examples:
                probe_pairs.append((ex["args"], ex["expected"]))

            # 4. Declared invariants.
            for prop in properties:
                pr = _check_property_values(prop, probe_pairs, function, code, self.sandbox, timeout)
                report["properties"][prop] = pr
                if not pr["passed"]:
                    report["critique"].append(f"Invariant '{prop}' failed.")

        # 5. Bounded-verification critique and score.
        if len(examples) < 3:
            report["warnings"].append(
                f"only {len(examples)} example(s): specification may be underdetermined; add distinguishing examples")
        if not properties:
            report["warnings"].append("no invariants declared; verification is bounded to examples and adversarial probes")
        report["warnings"].append("bounded verification does not constitute an unbounded proof of correctness")
        ex_ratio = ex_pass / max(1, len(examples))
        checks_ok = sum(1 for c in checks if report["checks"][c]["passed"])
        checks_ratio = checks_ok / max(1, len(checks)) if checks else 1.0
        props_ok = sum(1 for p in properties if report["properties"][p]["passed"])
        props_ratio = props_ok / max(1, len(properties)) if properties else 1.0
        report["score"] = round(0.5 * ex_ratio + 0.3 * checks_ratio + 0.2 * props_ratio, 4)
        report["passed"] = bool(
            ex_pass == len(examples)
            and all(report["checks"][c]["passed"] for c in checks)
            and all(report["properties"][p]["passed"] for p in properties)
            and not report["timed_out"]
        )
        report["elapsed_s"] = round(time.perf_counter() - t0, 4)
        return report

    def verify_task(self, task: dict[str, Any], code: str, function: str | None = None,
                    timeout: float = 5.0, max_probes: int = 16) -> dict[str, Any]:
        return self.verify(
            code=code,
            function=function or task["name"],
            examples=task["examples"],
            checks=task.get("checks", DEFAULT_CHECKS),
            properties=task.get("properties", []),
            timeout=timeout,
            max_probes=max_probes,
        )
