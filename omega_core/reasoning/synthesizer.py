"""First-principles program synthesis from input/output examples.

This is not template retrieval: a typed expression grammar (numeric
transformations, predicates, sequence operators, folds, filters and maps) is
enumerated bottom-up, deduplicated by *observational equivalence* on the
examples, filtered by exact input/output agreement, and ranked by Kolmogorov-
style code length.  Surviving candidates are handed to the Sandbox+Verifier.

Supported task families
-----------------------
* list[number] -> number (sums/counts over mapped and filtered streams, ...)
* list[number] -> list[number] (filter/map/sort/unique/prefix/difference/...)
* number -> number (integer/float functions, factorial, digit ops, ...)
* string -> string/number/bool (case, reversal, counting, ...)
* list[string] -> list/string
* 2 arguments: numeric, string, list+int, list+list
"""

from __future__ import annotations

import itertools
import keyword
import math
import operator
import re
from typing import Any, Callable

from ..utils import safe_name

RESERVED_ARG_NAMES = {
    "math", "itertools", "operator", "functools", "dict", "set", "sorted", "len", "sum", "abs",
    "min", "max", "range", "list", "reversed", "zip", "enumerate", "any", "all", "int", "float",
    "str", "bool", "tuple", "round", "map", "filter", "print", "slice", "True", "False", "None",
    "v", "s",
}

EVAL_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "filter": filter, "float": float, "int": int, "len": len, "list": list, "map": map,
    "max": max, "min": min, "range": range, "reversed": reversed, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "math": math, "itertools": itertools, "operator": operator,
}

NUM_PROBES = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 25, 100)


# =========================================================================== normalisation
def _default_arg_names(n: int) -> list[str]:
    if n == 1:
        return ["x"]
    if n == 2:
        return ["a", "b"]
    if n == 3:
        return ["a", "b", "c"]
    return [chr(ord("a") + i) for i in range(n)]


def _validate_arg_names(names: list[str], arity: int) -> list[str]:
    if names is None:
        names = _default_arg_names(arity)
    if not isinstance(names, list) or len(names) != arity:
        raise ValueError(f"args_names must be a list of length {arity}")
    out: list[str] = []
    for name in names:
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"invalid argument name: {name!r}")
        if name.startswith("_") or name in RESERVED_ARG_NAMES:
            raise ValueError(f"reserved argument name: {name!r}")
        out.append(name)
    if len(set(out)) != len(out):
        raise ValueError("duplicate argument names")
    return out


def normalize_task(spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError("task spec must be a JSON object")
    name = safe_name(spec.get("name") or "invented_function", "invented_function")
    if keyword.iskeyword(name) or name in RESERVED_ARG_NAMES or name.startswith("_"):
        raise ValueError(f"invalid function name: {name!r}")
    raw_examples = spec.get("examples")
    if not isinstance(raw_examples, list) or not raw_examples:
        raise ValueError("task requires a non-empty 'examples' list")
    examples: list[dict[str, Any]] = []
    for idx, ex in enumerate(raw_examples):
        if not isinstance(ex, dict):
            raise ValueError(f"example #{idx} must be an object")
        if "args" in ex:
            args = ex["args"]
            if not isinstance(args, list):
                raise ValueError(f"example #{idx}: 'args' must be a list")
        elif "input" in ex:
            args = [ex["input"]]
        else:
            raise ValueError(f"example #{idx} needs 'args' or 'input'")
        if "expected" in ex:
            expected = ex["expected"]
        elif "output" in ex:
            expected = ex["output"]
        else:
            raise ValueError(f"example #{idx} needs 'expected' or 'output'")
        examples.append({"args": args, "expected": expected})
    arity = len(examples[0]["args"])
    if arity == 0:
        raise ValueError("at least one argument is required")
    for ex in examples:
        if len(ex["args"]) != arity:
            raise ValueError("all examples must use the same number of arguments")
    arg_names = _validate_arg_names(spec.get("args_names"), arity)
    checks = spec.get("checks")
    if checks is None:
        checks = ["total", "deterministic", "pure"]
    if not isinstance(checks, list) or not all(isinstance(c, str) for c in checks):
        raise ValueError("'checks' must be a list of strings")
    allowed_checks = {"total", "deterministic", "pure"}
    bad = [c for c in checks if c not in allowed_checks]
    if bad:
        raise ValueError(f"unknown checks: {bad}; allowed={sorted(allowed_checks)}")
    properties = spec.get("properties") or []
    if not isinstance(properties, list):
        raise ValueError("'properties' must be a list")
    allowed_props = {"sorted", "permutation", "idempotent", "nonnegative_output"}
    bad_props = [p for p in properties if p not in allowed_props]
    if bad_props:
        raise ValueError(f"unknown properties: {bad_props}; allowed={sorted(allowed_props)}")
    return {
        "name": name,
        "description": str(spec.get("description") or ""),
        "domain": str(spec.get("domain") or "general"),
        "args_names": arg_names,
        "examples": examples,
        "checks": list(dict.fromkeys(checks)),
        "properties": list(dict.fromkeys(properties)),
        "max_candidates": max(1, min(int(spec.get("max_candidates", 4)), 8)),
        "source": str(spec.get("source") or "user-spec"),
    }


# =========================================================================== helpers
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def values_equal(got: Any, expected: Any, tol: float = 1e-7) -> bool:
    if isinstance(expected, bool) or isinstance(got, bool):
        return isinstance(expected, bool) and isinstance(got, bool) and got == expected
    if _is_num(expected) and _is_num(got):
        try:
            if math.isnan(float(got)) or math.isnan(float(expected)):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
        if _is_int(expected) and _is_int(got):
            return got == expected
        return abs(float(got) - float(expected)) <= tol * max(1.0, abs(float(got)), abs(float(expected)))
    if isinstance(expected, str):
        return isinstance(got, str) and got == expected
    if isinstance(expected, list):
        return isinstance(got, list) and len(got) == len(expected) and all(
            values_equal(g, e, tol) for g, e in zip(got, expected))
    if isinstance(expected, tuple):
        return isinstance(got, tuple) and len(got) == len(expected) and all(
            values_equal(g, e, tol) for g, e in zip(got, expected))
    if isinstance(expected, dict):
        return isinstance(got, dict) and set(got.keys()) == set(expected.keys()) and all(
            values_equal(got[k], expected[k], tol) for k in expected)
    if expected is None:
        return got is None
    return got == expected


def _freeze(v: Any, depth: int = 0) -> Any:
    if depth > 8:
        return ("deep",)
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, int):
        return ("i", v)
    if isinstance(v, float):
        if math.isnan(v):
            return ("f", "nan")
        if math.isinf(v):
            return ("f", "inf" if v > 0 else "-inf")
        return ("f", f"{v:.8g}")
    if isinstance(v, str):
        return ("s", v[:2000])
    if isinstance(v, list):
        return ("l", len(v), tuple(_freeze(x, depth + 1) for x in v[:300]))
    if isinstance(v, tuple):
        return ("t", len(v), tuple(_freeze(x, depth + 1) for x in v[:300]))
    if isinstance(v, dict):
        return ("d", tuple(sorted((str(k), _freeze(val, depth + 1)) for k, val in list(v.items())[:200])))
    return ("o", repr(v)[:500])


def _eval_expr(expr: str, arg_names: list[str], args: list[Any]) -> tuple[bool, Any, str | None]:
    local = dict(zip(arg_names, args))
    try:
        value = eval(expr, EVAL_GLOBALS, local)  # noqa: S307 - generated from trusted templates only
        return True, value, None
    except Exception as exc:  # noqa: BLE001
        return False, None, f"{type(exc).__name__}: {exc}"


def _match_and_signature(expr: str, task: dict[str, Any]) -> tuple[bool, tuple[Any, ...]]:
    sig: list[Any] = []
    for ex in task["examples"]:
        ok, value, _ = _eval_expr(expr, task["args_names"], ex["args"])
        if not ok or not values_equal(value, ex["expected"]):
            return False, ()
        sig.append(_freeze(value))
    return True, tuple(sig)


def _needed_imports(expr: str) -> list[str]:
    mods = []
    for mod in ("math", "itertools", "operator", "functools"):
        if re.search(rf"\b{mod}\.", expr):
            mods.append(mod)
    return mods


def build_function_code(name: str, args_names: list[str], expr: str) -> str:
    imports = _needed_imports(expr)
    lines = [f"def {name}({', '.join(args_names)}):"]
    for mod in imports:
        lines.append(f"    import {mod}")
    lines.append(f"    return {expr}")
    return "\n".join(lines) + "\n"


def public_task(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": task["name"],
        "description": task["description"],
        "domain": task["domain"],
        "args_names": task["args_names"],
        "num_examples": len(task["examples"]),
        "checks": task["checks"],
        "properties": task["properties"],
    }


# =========================================================================== numeric grammar
def _sig_scalar(v: Any) -> Any:
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, int):
        return ("i", v)
    if isinstance(v, float):
        return ("f", f"{v:.7g}")
    return ("o", repr(v)[:40])


def _unary_num_ops() -> list[Callable[[str], str]]:
    return [
        lambda e: f"abs({e})",
        lambda e: f"({e} + 1)",
        lambda e: f"({e} - 1)",
        lambda e: f"({e} * 2)",
        lambda e: f"({e} // 2)",
        lambda e: f"(-{e})",
        lambda e: f"({e} * {e})",
        lambda e: f"({e} % 2)",
        lambda e: f"({e} % 3)",
        lambda e: f"({e} + 2)",
        lambda e: f"({e} ** 2)",
    ]


def _numeric_transform_exprs(probes: list[Any], max_depth: int = 3, keep: int = 60) -> list[str]:
    ops = _unary_num_ops()
    seen: dict[Any, str] = {}
    depth_of: dict[str, int] = {}
    results: list[str] = []

    def signature(expr: str) -> tuple[Any, ...] | None:
        vals = []
        for pv in probes:
            if not _is_num(pv):
                continue
            ok, val, _ = _eval_expr(expr, ["v"], [pv])
            if not ok or not _is_num(val) or (isinstance(val, float) and not math.isfinite(val)):
                return None
            if isinstance(val, int) and val.bit_length() > 512:
                return None
            vals.append(_sig_scalar(val))
        return tuple(vals)

    base_sig = signature("v")
    if base_sig is not None:
        seen[base_sig] = "v"
        results.append("v")
        depth_of["v"] = 0
    level = ["v"]
    for depth in range(1, max_depth + 1):
        nxt: list[str] = []
        for e in level:
            for op in ops:
                ne = op(e)
                if len(ne) > 90:
                    continue
                sig = signature(ne)
                if sig is None or sig in seen:
                    continue
                seen[sig] = ne
                depth_of[ne] = depth
                results.append(ne)
                nxt.append(ne)
        level = nxt
        if not level:
            break
    results.sort(key=lambda e: (depth_of[e], len(e), e))
    return results[:keep]


def _predicate_exprs(probes: list[Any], keep_base: int = 16, keep_total: int = 36) -> list[str]:
    numeric_probes = sorted({pv for pv in probes if _is_num(pv)} | set(range(-3, 11)))
    atoms = ["v", "(v + 1)", "(v - 1)", "(v * 2)", "abs(v)", "(v * v)", "(v // 2)"]
    comparison_ops = ["< 0", "> 0", "<= 0", ">= 0", "== 0", "!= 0"]
    raw: list[tuple[str, int]] = []
    for atom in atoms:
        for op in comparison_ops:
            raw.append((f"{atom} {op}", 0))
        if atom != "(v * v)":
            raw.append((f"{atom} % 2 == 0", 0))
            raw.append((f"{atom} % 2 != 0", 0))
    raw.extend([("v % 3 == 0", 0), ("v % 3 != 0", 0), ("v % 5 == 0", 0), ("v % 5 != 0", 0)])
    # De-duplicate by text and by truth-table on probes.
    seen_codes: set[str] = set()
    seen_tables: dict[tuple[bool, ...], str] = {}
    base: list[str] = []
    for code, _ in sorted(raw, key=lambda item: (len(item[0]), item[0])):
        if code in seen_codes:
            continue
        seen_codes.add(code)
        table: list[bool] = []
        ok = True
        for pv in numeric_probes:
            good, val, _ = _eval_expr(code, ["v"], [pv])
            if not good or not isinstance(val, bool):
                ok = False
                break
            table.append(val)
        if not ok:
            continue
        key = tuple(table)
        if len(set(key)) < 2 or key in seen_tables:
            continue
        seen_tables[key] = code
        base.append(code)
        if len(base) >= keep_base:
            break
    all_preds: list[str] = list(base)
    conjunctions: list[tuple[str, tuple[bool, ...]]] = []
    for a, b in itertools.combinations(base, 2):
        code = f"({a}) and ({b})"
        table = []
        ok = True
        for pv in numeric_probes:
            good, val, _ = _eval_expr(code, ["v"], [pv])
            if not good or not isinstance(val, bool):
                ok = False
                break
            table.append(val)
        if not ok:
            continue
        key = tuple(table)
        if len(set(key)) < 2 or key in seen_tables:
            continue
        seen_tables[key] = code
        conjunctions.append((code, key))
    conjunctions.sort(key=lambda item: (len(item[0]), item[0]))
    base_set = set(base)
    for code, _ in conjunctions:
        if code not in base_set:
            all_preds.append(code)
            base_set.add(code)
        if len(all_preds) >= keep_total:
            break
    return all_preds


def _number_probes(task: dict[str, Any]) -> list[Any]:
    vals: list[Any] = list(NUM_PROBES)
    for ex in task["examples"]:
        for arg in ex["args"]:
            if _is_num(arg):
                vals.append(arg)
            elif isinstance(arg, list):
                vals.extend(a for a in arg if _is_num(a))
    # Preserve order, unique by value+type.
    out: list[Any] = []
    seen: set[Any] = set()
    for v in vals:
        key = _sig_scalar(v)
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


# =========================================================================== generators
def _add_candidate(store: dict[Any, dict[str, Any]], expr: str, sig: Any, strategy: str,
                   complexity: int | None = None) -> None:
    if len(expr) > 320 or "__" in expr:
        return
    complexity = len(expr) if complexity is None else complexity
    old = store.get(sig)
    if old is None or (complexity, expr) < (old["complexity"], old["expr"]):
        store[sig] = {"expr": expr, "complexity": complexity, "strategy": strategy}


def _gen_list_numeric(task: dict[str, Any], store: dict[Any, dict[str, Any]], probes: list[Any]) -> None:
    arg = task["args_names"][0]
    examples = task["examples"]
    expected = [ex["expected"] for ex in examples]
    all_lists = all(isinstance(e, list) for e in expected)
    all_nums = all(_is_num(e) for e in expected)
    all_bools = all(isinstance(e, bool) for e in expected)
    if not (all_lists or all_nums or all_bools):
        return

    f_exprs = _numeric_transform_exprs(probes, max_depth=3, keep=56)
    predicates = _predicate_exprs(probes)

    # The outer argument keeps the user's argument name; comprehension
    # variables are always called 'v' (the name 'v' is reserved).
    outer = arg

    # ------------------------------ scalar (number / bool) outputs
    if all_nums or all_bools:
        direct = ["len({o})", "sum({o})", "min({o})", "max({o})", "max({o}) - min({o})"]
        for tmpl in direct:
            expr = tmpl.format(o=outer)
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "list_aggregate")
        # Plain sum of transformed elements.
        for f in f_exprs:
            expr = f"sum(({f}) for v in {outer})"
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "sum_map")
        if all_bools:
            for p in predicates:
                expr = f"any(({p}) for v in {outer})"
                matched, sig = _match_and_signature(expr, task)
                if matched:
                    _add_candidate(store, expr, sig, "list_quantifier")
                expr = f"all(({p}) for v in {outer})"
                matched, sig = _match_and_signature(expr, task)
                if matched:
                    _add_candidate(store, expr, sig, "list_quantifier")
        # Sums over filtered/mapped streams.
        for f in f_exprs:
            for p in predicates:
                expr = f"sum(({f}) for v in {outer} if {p})"
                matched, sig = _match_and_signature(expr, task)
                if matched:
                    _add_candidate(store, expr, sig, "filter_map_sum")
        # Counts over filtered streams.
        for p in predicates:
            expr = f"sum(1 for v in {outer} if {p})"
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "filter_count")
        # Extreme values over transformed/filtered streams (non-empty required).
        for f in f_exprs:
            if f == "v":
                continue
            for agg in ("min", "max"):
                expr = f"{agg}(({f}) for v in {outer})"
                matched, sig = _match_and_signature(expr, task)
                if matched:
                    _add_candidate(store, expr, sig, f"list_{agg}_map")
            for p in predicates:
                for agg in ("min", "max"):
                    expr = f"{agg}(({f}) for v in {outer} if {p})"
                    matched, sig = _match_and_signature(expr, task)
                    if matched:
                        _add_candidate(store, expr, sig, f"filter_{agg}_map")
        return

    # ------------------------------ list outputs
    base_to_wrappers: list[tuple[str, Callable[[list[Any]], list[Any]]]] = [
        ("identity", lambda out: list(out)),
        ("sorted", lambda out: sorted(out)),
        ("sorted_rev", lambda out: sorted(out, reverse=True)),
        ("reversed", lambda out: list(reversed(out))),
        ("unique", lambda out: list(dict.fromkeys(out))),
        ("sorted_unique", lambda out: sorted(set(out))),
    ]
    wrapper_code = {
        "identity": lambda e: f"{e}",
        "sorted": lambda e: f"sorted({e})",
        "sorted_rev": lambda e: f"sorted({e}, reverse=True)",
        "reversed": lambda e: f"list(reversed({e}))",
        "unique": lambda e: f"list(dict.fromkeys({e}))",
        "sorted_unique": lambda e: f"sorted(set({e}))",
    }

    base_exprs: list[str] = []
    seen_base: set[str] = set()

    def add_base(e: str) -> None:
        if e not in seen_base and len(e) <= 240:
            seen_base.add(e)
            base_exprs.append(e)

    add_base(outer)
    add_base(f"{outer}[::-1]")
    add_base(f"{outer}[::2]")
    add_base(f"{outer}[1::2]")
    add_base(f"[v for v in {outer} if v > 0]")
    add_base(f"list(itertools.accumulate({outer}))")
    add_base(f"list(itertools.accumulate({outer}, operator.mul))")
    add_base(f"list(itertools.accumulate({outer}, max))")
    add_base(f"list(itertools.accumulate({outer}, min))")
    add_base(f"[b - a for a, b in zip({outer}, {outer}[1:])]")
    add_base(f"[a + b for a, b in zip({outer}, {outer}[1:])]")
    add_base(f"[v for i, v in enumerate({outer}) if i % 2 == 0]")
    add_base(f"[v for i, v in enumerate({outer}) if i % 2 == 1]")
    for p in predicates:
        add_base(f"[v for v in {outer} if {p}]")
    for f in f_exprs:
        if f != "v":
            add_base(f"[{f} for v in {outer}]")
    for f in f_exprs:
        if f == "v":
            continue
        for p in predicates:
            add_base(f"[{f} for v in {outer} if {p}]")

    for base in base_exprs:
        outputs: list[list[Any]] = []
        valid = True
        for ex in examples:
            ok, val, _ = _eval_expr(base, [arg], ex["args"])
            if not ok or not isinstance(val, list):
                valid = False
                break
            outputs.append(val)
        if not valid:
            continue
        for wname, wfn in base_to_wrappers:
            try:
                wrapped = [wfn(out) for out in outputs]
            except Exception:  # noqa: BLE001
                continue
            if all(values_equal(got, exp) for got, exp in zip(wrapped, expected)):
                sig = tuple(_freeze(v) for v in wrapped)
                _add_candidate(store, wrapper_code[wname](base), sig, f"list_{wname}")


def _gen_numeric_scalar(task: dict[str, Any], store: dict[Any, dict[str, Any]], probes: list[Any]) -> None:
    arg = task["args_names"][0]
    all_int = all(_is_int(ex["args"][0]) for ex in task["examples"])
    # Compose unary transforms up to depth 4, matching against examples on the fly.
    ops = _unary_num_ops()
    seen: dict[Any, str] = {}

    def probe_sig(expr: str) -> tuple[Any, ...] | None:
        vals = []
        for pv in probes:
            if not _is_num(pv):
                continue
            ok, val, _ = _eval_expr(expr, ["v"], [pv])
            if not ok or not _is_num(val) or (isinstance(val, float) and not math.isfinite(val)):
                return None
            if isinstance(val, int) and val.bit_length() > 256:
                return None
            vals.append(_sig_scalar(val))
        return tuple(vals)

    def remap(expr: str) -> str:
        return re.sub(r"(?<![\w.])v(?![\w])", arg, expr)

    level = ["v"]
    sig0 = probe_sig("v")
    if sig0 is not None:
        seen[sig0] = "v"
    specials = [
        "math.factorial(v)", "math.isqrt(v)", "math.gcd(v, 0)", "abs(v)",
        "sum(range(1, v + 1))", "v * (v + 1) // 2", "sum(i * i for i in range(1, v + 1))",
        "v * (v + 1) * (2 * v + 1) // 6", "len(str(abs(v)))",
        "sum(int(d) for d in str(abs(v)))", "int(str(abs(v))[::-1])",
        "round((((1 + math.sqrt(5)) / 2) ** v - ((1 - math.sqrt(5)) / 2) ** v) / math.sqrt(5))",
    ]
    for depth in range(0, 5):
        for e in level:
            expr = remap(e)
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "unary_closure")
        if depth == 4:
            break
        nxt: list[str] = []
        for e in level:
            for op in ops:
                ne = op(e)
                if len(ne) > 70:
                    continue
                ps = probe_sig(ne)
                if ps is None or ps in seen:
                    continue
                seen[ps] = ne
                nxt.append(ne)
        level = nxt
        if not level:
            break
    for sp in specials:
        if not all_int and ("factorial" in sp or "isqrt" in sp or "range" in sp or "gcd" in sp):
            continue
        expr = remap(sp)
        matched, sig = _match_and_signature(expr, task)
        if matched:
            _add_candidate(store, expr, sig, "math_identity")
    if all(isinstance(ex["expected"], bool) for ex in task["examples"]):
        for p in _predicate_exprs(probes):
            expr = re.sub(r"(?<![\w.])v(?![\w])", arg, p)
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "scalar_predicate")


def _gen_string(task: dict[str, Any], store: dict[Any, dict[str, Any]]) -> None:
    arg = task["args_names"][0]
    x = arg
    templates = [
        f"{x}", f"{x}.upper()", f"{x}.lower()", f"{x}.title()", f"{x}.capitalize()",
        f"{x}.swapcase()", f"{x}.strip()", f"{x}[::-1]", f"len({x})", f"{x}.upper()[::-1]",
        f"{x}.lower()[::-1]", f"{x}.swapcase()[::-1]", f"len({x}.split())",
        f"sum(c.lower() in 'aeiou' for c in {x})",
        f"sum(c.isalpha() and c.lower() not in 'aeiou' for c in {x})",
        f"sum(c.isalpha() for c in {x})", f"sum(c.isdigit() for c in {x})",
        f"sum(c.isupper() for c in {x})", f"sum(c.islower() for c in {x})",
        f"sum(c.isspace() for c in {x})", f"{x}.count('a')", f"{x}.count(' ')", f"{x}.count('.')",
        f"len(set({x}))", f"len(set(c.lower() for c in {x} if c.isalpha()))",
        f"''.join(c for c in {x} if c.isalpha())",
        f"''.join(c for c in {x} if c.isalnum())",
        f"''.join(c for c in {x} if c.isalpha()).lower()",
        f"''.join(c for c in {x} if c.isalpha()).upper()",
        f"''.join(sorted({x}))", f"''.join(sorted(set({x})))",
        f"''.join(sorted({x}, reverse=True))", f"''.join(reversed({x}))",
        f"' '.join({x}.split()[::-1])", f"' '.join(sorted({x}.split()))",
        f"' '.join(sorted({x}.split(), key=len))", f"{x}.replace(' ', '')",
        f"{x} == {x}[::-1]", f"len({x}) == len(set({x}))", f"bool({x} and {x}.strip())",
        f"{x}.endswith({x}[0]) if {x} else True", f"{x}.startswith({x}[-1]) if {x} else True",
        f"any(c.isdigit() for c in {x})", f"all(c.isalnum() for c in {x})",
        f"''.join(c for c in {x} if c not in 'aeiouAEIOU')",
        f"''.join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate({x}))",
        f"{x}[0] if {x} else ''", f"{x}[-1] if {x} else ''",
        f"{x} + {x}", f"{x} + {x}[::-1]",
    ]
    for expr in dict.fromkeys(templates):
        matched, sig = _match_and_signature(expr, task)
        if matched:
            _add_candidate(store, expr, sig, "string_combinator")


def _gen_str_list(task: dict[str, Any], store: dict[Any, dict[str, Any]], probes: list[Any]) -> None:
    arg = task["args_names"][0]
    x = arg
    templates = [
        f"{x}", f"sorted({x})", f"sorted({x}, reverse=True)", f"list(reversed({x}))",
        f"sorted({x}, key=len)", f"sorted({x}, key=len, reverse=True)",
        f"[s.upper() for s in {x}]", f"[s.lower() for s in {x}]", f"[s[::-1] for s in {x}]",
        f"[len(s) for s in {x}]", f"[s.capitalize() for s in {x}]",
        f"' '.join({x})", f"''.join({x})", f"' '.join(sorted({x}))", f"'-'.join({x})",
        f"sorted(set({x}))", f"list(dict.fromkeys({x}))", f"list(dict.fromkeys(s.lower() for s in {x}))",
        f"len({x})", f"sum(len(s) for s in {x})", f"max((len(s) for s in {x}), default=0)",
        f"min((len(s) for s in {x}), default=0)",
    ]
    for expr in dict.fromkeys(templates):
        matched, sig = _match_and_signature(expr, task)
        if matched:
            _add_candidate(store, expr, sig, "string_list_combinator")
    f_exprs = _numeric_transform_exprs(probes, max_depth=2, keep=24)
    predicates = _predicate_exprs(probes, keep_base=10, keep_total=16)
    for f in f_exprs:
        for p in predicates:
            expr = f"sum(({f}) for s in {x} if {p.replace('v', 's')})"
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "str_list_numeric")


def _gen_two_args(task: dict[str, Any], store: dict[Any, dict[str, Any]], probes: list[Any]) -> None:
    arg0, arg1 = task["args_names"]
    examples = task["examples"]
    a0 = [ex["args"][0] for ex in examples]
    a1 = [ex["args"][1] for ex in examples]

    def all_type(vals: list[Any], pred: Callable[[Any], bool]) -> bool:
        return all(pred(v) for v in vals)

    num = _is_num
    if all_type(a0, num) and all_type(a1, num):
        exprs = [
            f"{arg0} + {arg1}", f"{arg0} - {arg1}", f"{arg1} - {arg0}", f"{arg0} * {arg1}",
            f"{arg0} / {arg1}", f"{arg0} // {arg1}", f"{arg0} % {arg1}", f"{arg1} % {arg0}",
            f"{arg0} ** {arg1}", f"abs({arg0} - {arg1})", f"abs({arg0} + {arg1})",
            f"max({arg0}, {arg1})", f"min({arg0}, {arg1})", f"({arg0} + {arg1}) / 2",
            f"({arg0} + {arg1}) // 2", f"math.gcd({arg0}, {arg1})", f"math.lcm({arg0}, {arg1})",
            f"math.comb({arg0}, {arg1})", f"{arg0} * {arg0} + {arg1} * {arg1}",
            f"({arg0} + {arg1}) ** 2", f"{arg0} * 2 + {arg1}", f"{arg0} + {arg1} * 2",
            f"max({arg0}, {arg1}) - min({arg0}, {arg1})", f"int({arg0} == {arg1})",
            f"{arg0} if {arg0} > {arg1} else {arg1}", f"{arg1} if {arg0} > {arg1} else {arg0}",
            f"({arg0} + {arg1}) % 2 == 0",
        ]
        for expr in exprs:
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "binary_numeric")
    if all_type(a0, lambda v: isinstance(v, str)) and all_type(a1, lambda v: isinstance(v, str)):
        x, y = arg0, arg1
        exprs = [
            f"{x} + {y}", f"{x} + ' ' + {y}", f"{x} + ', ' + {y}", f"len({x}) + len({y})",
            f"{x} == {y}", f"{x} in {y}", f"{y} in {x}", f"{x}.upper() + {y}.upper()",
            f"{x} + {y}[::-1]", f"{x}[::-1] + {y}", f"min({x}, {y})", f"max({x}, {y})",
            f"{x} if len({x}) >= len({y}) else {y}", f"len({x} + {y})",
            f"sum(c in 'aeiouAEIOU' for c in {x} + {y})", f"''.join(sorted({x} + {y}))",
            f"{x}.startswith({y})", f"{y}.startswith({x})", f"{x}.find({y})",
        ]
        for expr in exprs:
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "binary_string")
    lists0 = all_type(a0, lambda v: isinstance(v, list))
    lists1 = all_type(a1, lambda v: isinstance(v, list))
    ints0 = all_type(a0, _is_int)
    ints1 = all_type(a1, _is_int)
    if lists0 and ints1:
        x, k = arg0, arg1
        exprs = [
            f"{x}[:{k}]", f"{x}[{k}:]", f"{x}[-{k}:]", f"{x}[:-{k}]",
            f"{x}[{k} - 1] if {k} else None", f"[v * {k} for v in {x}]", f"[v + {k} for v in {x}]",
            f"[v for v in {x} if v > {k}]", f"[v for v in {x} if v < {k}]",
            f"sorted({x})[:{k}]", f"sorted({x})[-{k}:]", f"sum({x}[:{k}])",
            f"sum(sorted({x})[-{k}:])", f"sum(v for v in {x} if v > {k})",
            f"sum(v for v in {x} if v % {k} == 0)",
            f"len([v for v in {x} if v > {k}])", f"{x}[::{k}]",
        ]
        for expr in exprs:
            if not expr:
                continue
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "list_int_combinator")
    if ints0 and lists1:
        k, x = arg0, arg1
        exprs = [
            f"{x}[:{k}]", f"{x}[{k}:]", f"[v * {k} for v in {x}]", f"[v + {k} for v in {x}]",
            f"[v for v in {x} if v > {k}]", f"sorted({x})[:{k}]", f"sum({x}[:{k}])",
        ]
        for expr in exprs:
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "list_int_combinator")
    if lists0 and lists1:
        x, y = arg0, arg1
        exprs = [
            f"{x} + {y}", f"sorted({x} + {y})", f"list(dict.fromkeys({x} + {y}))",
            f"{x} + {y}[::-1]", f"[u + v for u, v in zip({x}, {y})]",
            f"sorted(set({x}) & set({y}))", f"sorted(set({x}) | set({y}))",
            f"sum({x}) + sum({y})", f"len({x}) + len({y})",
            f"[u for u, v in zip({x}, {y}) if u == v]",
        ]
        for expr in exprs:
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "binary_list")
    if lists0 and all_type(a1, lambda v: isinstance(v, str)):
        x, s = arg0, arg1
        exprs = [
            f"[v for v in {x} if v == {s}]", f"[v for v in {x} if v != {s}]",
            f"[v for v in {x} if str(v) == {s}]", f"len([v for v in {x} if v == {s}])",
        ]
        for expr in exprs:
            matched, sig = _match_and_signature(expr, task)
            if matched:
                _add_candidate(store, expr, sig, "list_value_filter")


# =========================================================================== public API
class ProgramSynthesizer:
    """Enumerative + observational-equivalence program synthesizer."""

    def generate(self, spec: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        task = normalize_task(spec)
        store: dict[Any, dict[str, Any]] = {}
        probes = _number_probes(task)
        examples = task["examples"]
        arity = len(task["args_names"])
        args0 = [ex["args"][0] for ex in examples]
        if arity == 1:
            if all(isinstance(v, list) for v in args0):
                elts = [x for v in args0 for x in v]
                if all(_is_num(x) for x in elts) and elts:
                    _gen_list_numeric(task, store, probes)
                elif all(isinstance(x, str) for x in elts) and elts:
                    _gen_str_list(task, store, probes)
            elif all(_is_num(v) for v in args0):
                _gen_numeric_scalar(task, store, probes)
            elif all(isinstance(v, str) for v in args0):
                _gen_string(task, store)
        elif arity == 2:
            _gen_two_args(task, store, probes)

        ranked = sorted(store.values(), key=lambda c: (c["complexity"], c["expr"]))
        candidates: list[dict[str, Any]] = []
        for item in ranked[: task["max_candidates"]]:
            expr = item["expr"]
            code = build_function_code(task["name"], task["args_names"], expr)
            if "__" in code or len(code) > 4000:
                continue
            candidates.append({
                "name": task["name"],
                "expression": expr,
                "code": code,
                "complexity": int(item["complexity"]),
                "strategy": item["strategy"],
            })
        return task, candidates
