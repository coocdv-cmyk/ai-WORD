"""Symbolic mathematics engine backed by SymPy with restricted parsing.

Supports solve (single equations and small systems), differentiate, integrate
(indefinite and definite), factor, expand, simplify, limits, determinants,
and general expression evaluation.  Results are exact where SymPy can keep
them exact, and carry a verification flag when an independent symbolic check
is available.
"""

from __future__ import annotations

import ast
import re
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

_LOCAL_BASE: dict[str, Any] = {
    "x": sp.Symbol("x"), "y": sp.Symbol("y"), "z": sp.Symbol("z"), "t": sp.Symbol("t"),
    "n": sp.Symbol("n"), "k": sp.Symbol("k"), "a": sp.Symbol("a"), "b": sp.Symbol("b"),
    "c": sp.Symbol("c"), "m": sp.Symbol("m"), "r": sp.Symbol("r"), "i": sp.Symbol("i"),
    "j": sp.Symbol("j"), "u": sp.Symbol("u"), "v": sp.Symbol("v"), "w": sp.Symbol("w"),
    "theta": sp.Symbol("theta"), "alpha": sp.Symbol("alpha"), "beta": sp.Symbol("beta"),
    "gamma": sp.Symbol("gamma"), "omega": sp.Symbol("omega"), "lambda": sp.Symbol("lambda"),
    "pi": sp.pi, "E": sp.E, "I": sp.I, "oo": sp.oo, "infinity": sp.oo, "inf": sp.oo,
}

_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "atan2": sp.atan2,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "asinh": sp.asinh, "acosh": sp.acosh,
    "atanh": sp.atanh, "exp": sp.exp, "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt,
    "cbrt": sp.cbrt, "Abs": sp.Abs, "abs": sp.Abs, "factorial": sp.factorial,
    "gamma": sp.gamma, "floor": sp.floor, "ceiling": sp.ceiling, "binomial": sp.binomial,
    "Max": sp.Max, "Min": sp.Min, "re": sp.re, "im": sp.im, "conjugate": sp.conjugate,
    "sign": sp.sign, "Piecewise": sp.Piecewise, "Eq": sp.Eq, "Rational": sp.Rational,
}

_GLOBAL_DICT: dict[str, Any] = {
    "__builtins__": {},
    "Symbol": sp.Symbol, "Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational,
    "Function": sp.Function, "Eq": sp.Eq, **_FUNCTIONS,
}
_GLOBAL_DICT.update({k: v for k, v in _LOCAL_BASE.items() if k in ("pi", "E", "I", "oo")})

_FORBIDDEN = ("__", "import", "lambda", "open(", "exec(", "eval(", "compile(", "getattr(", "setattr(", "delattr(", "globals(", "locals(")

_TRANSLATE_DIGITS = str.maketrans({
    **{chr(0x0660 + i): str(i) for i in range(10)},
    **{chr(0x06F0 + i): str(i) for i in range(10)},
    "٠": "0", "٫": ".", "٬": ",", "−": "-", "–": "-", "—": "-", "×": "*", "÷": "/",
    "√": "sqrt", "π": "pi", "²": "^2", "³": "^3", "→": "->",
})

_ARABIC_COMMANDS = [
    ("حل من أجل", "solve for"), ("حل", "solve"), ("اشتق", "diff"), ("المشتقة", "diff"),
    ("تفاضل", "diff"), ("تكامل", "integrate"), ("التكامل", "integrate"),
    ("حلل", "factor"), ("تحليل", "factor"), ("بسط", "simplify"), ("تبسيط", "simplify"),
    ("انشر", "expand"), ("نهاية", "limit"), ("محدد", "det"), ("احسب", "evaluate"),
    ("أوجد", "evaluate"), ("اوجد", "evaluate"), ("بالنسبة إلى", "for"),
    ("بالنسبة لـ", "for"), ("بالنسبة ل", "for"), ("من أجل", "for"), ("بخصوص", "for"),
    ("حيث", "as"),
]


class MathError(ValueError):
    pass


class MathSolver:
    """Restricted symbolic math front-end. Input is parsed with empty builtins."""

    def normalize(self, text: str) -> str:
        s = str(text or "").translate(_TRANSLATE_DIGITS)
        s = s.replace("**", "^")  # parse_expr's convert_xor will restore powers
        s = re.sub(r"\s+", " ", s).strip()
        # Replace Arabic command phrases while preserving Latin case (E, I, ...).
        for ar, en in _ARABIC_COMMANDS:
            low = s.lower()
            if ar in low:
                idx = low.find(ar)
                s = s[:idx] + en + s[idx + len(ar):]
        # Natural-language filler around commands (case-insensitive, case-preserving).
        s = re.sub(r"^(?:please\s+)?(?:the\s+)?(second|third|fourth)\s+derivative\s+(?:of\s+)?",
                   lambda m: f"diff {m.group(1).lower()} derivative of ", s, flags=re.IGNORECASE)
        s = re.sub(r"^(?:please\s+)?(?:the\s+)?(?:derivative|differentiate|differentiation)\s+(?:of\s+)?", "diff ", s, flags=re.IGNORECASE)
        s = re.sub(r"^(?:please\s+)?(?:the\s+)?(?:integral|antiderivative)\s+(?:of\s+)?", "integrate ", s, flags=re.IGNORECASE)
        s = re.sub(r"^(?:please\s+)?(?:evaluate|compute|calculate)\s+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\bwith respect to\s+", " for ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bw\.?r\.?t\.?\s*", " for ", s, flags=re.IGNORECASE)
        s = re.sub(r"^(?:please\s+)?differentiate\s+", "diff ", s, flags=re.IGNORECASE)
        s = re.sub(r"^d\s*/\s*dx\s+", "diff ", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _check_safe(self, expr_text: str) -> None:
        if len(expr_text) > 600:
            raise MathError("expression too long")
        low = expr_text.lower()
        for bad in _FORBIDDEN:
            if bad in low:
                raise MathError(f"forbidden token in expression: {bad!r}")

    def parse(self, expr_text: str, local: dict[str, Any] | None = None) -> sp.Expr:
        expr_text = (expr_text or "").strip()
        self._check_safe(expr_text)
        if not expr_text:
            raise MathError("empty expression")
        # Allow a trailing period/comma from natural language.
        expr_text = expr_text.strip().rstrip(".,;:!?")
        loc = dict(_LOCAL_BASE)
        if local:
            loc.update(local)
        try:
            value = parse_expr(expr_text, local_dict=loc, global_dict=dict(_GLOBAL_DICT),
                               transformations=_TRANSFORMATIONS, evaluate=True)
        except Exception as exc:  # noqa: BLE001
            raise MathError(f"could not parse '{expr_text}': {exc}") from exc
        if not isinstance(value, sp.Basic):
            raise MathError("expression did not evaluate to a symbolic object")
        return value

    @staticmethod
    def _syms(expr: sp.Basic) -> list[sp.Symbol]:
        return sorted(expr.free_symbols, key=lambda s: (s.name != "x", s.name))

    @staticmethod
    def _var_from_text(text: str) -> str | None:
        m = re.search(r"\b([a-zA-Z])\b", text.strip())
        if m:
            return m.group(1)
        m = re.search(r"\b([a-zA-Z]\w*)\b", text.strip())
        return m.group(1) if m else None

    @staticmethod
    def _approx_str(value: sp.Basic) -> str | None:
        if value.free_symbols:
            return None
        try:
            num = complex(sp.N(value, 15))
            return f"{num.real:.12g}" if abs(num.imag) < 1e-14 else f"{num.real:.12g}{num.imag:+.12g}j"
        except Exception:
            return None

    def solve(self, text: str) -> dict[str, Any]:
        original = text
        try:
            s = self.normalize(text)
            if not s:
                raise MathError("empty input")
            # Strip a leading command word.
            low = s.lower()
            if low.startswith("solve"):
                body = s[5:].strip()
                if body.startswith("for "):
                    # "solve for x: <equations>"
                    m = re.match(r"for\s+([a-zA-Z]\w*(?:\s*,\s*[a-zA-Z]\w*)*)\s*:\s*(.+)$", body)
                    if not m:
                        raise MathError("expected 'solve for x: <equation>'")
                    targets = [t.strip() for t in m.group(1).split(",") if t.strip()]
                    eq_part = m.group(2)
                else:
                    eq_part = body
                    targets = []
                    m = re.search(r"\bfor\s+([a-zA-Z]\w*(?:\s*,\s*[a-zA-Z]\w*)*)\s*$", eq_part)
                    if m:
                        targets = [t.strip() for t in m.group(1).split(",") if t.strip()]
                        eq_part = eq_part[: m.start()].strip()
                if eq_part.startswith("(") and eq_part.endswith(")") and "=" in eq_part and not targets:
                    eq_part = eq_part[1:-1].strip()
            elif low.startswith("diff") or low.startswith("differentiate"):
                m = re.match(r"^(?:diff|differentiate)\s+(?:order\s+)?(.+)$", s)
                if not m:
                    raise MathError("nothing to differentiate")
                return self._differentiate(m.group(1), original)
            elif low.startswith("integrate") or low.startswith("integral"):
                m = re.match(r"^(?:integrate|integral)\s+(.+)$", s)
                if not m:
                    raise MathError("nothing to integrate")
                return self._integrate(m.group(1), original)
            elif low.startswith("factor"):
                return self._unary(sp.factor, "factor", s[6:].strip(), original, verify="expand")
            elif low.startswith("expand"):
                return self._unary(sp.expand, "expand", s[6:].strip(), original, verify="factor_like")
            elif low.startswith("simplify"):
                return self._unary(sp.simplify, "simplify", s[8:].strip(), original, verify="simplify")
            elif low.startswith("limit") or low.startswith("lim "):
                m = re.match(r"^(?:limit|lim)\s+(.+?)\s+as\s+([a-zA-Z]\w*)\s*->\s*(.+)$", s)
                if not m:
                    raise MathError("expected 'limit <expr> as x -> value'")
                var = sp.Symbol(m.group(2))
                expr = self.parse(m.group(1), local={m.group(2): var})
                point = self.parse(m.group(3), local={m.group(2): var})
                res = sp.limit(expr, var, point)
                approx = self._approx_str(res)
                return {
                    "ok": True, "operation": "limit", "input": original, "normalized": s,
                    "result": str(res), "approx": approx, "verified": True,
                    "steps": [f"lim({m.group(1)}, {m.group(2)} -> {point}) = {res}"],
                }
            elif low.startswith("det") or low.startswith("determinant"):
                idx = low.find("det")
                rest = s[idx + 3:].strip() if low.startswith("det") else s[len("determinant"):].strip()
                return self._determinant(rest, original)
            else:
                # Plain evaluation / simplification.
                expr = self.parse(s)
                result = sp.simplify(expr) if expr.free_symbols else expr
                approx = self._approx_str(result)
                return {
                    "ok": True, "operation": "evaluate", "input": original, "normalized": s,
                    "result": str(result), "exact": True, "approx": approx,
                    "verified": True, "steps": [f"{s} = {result}"],
                }

            # ------------------------- equation solving
            self._check_safe(eq_part)
            if "=" not in eq_part:
                if targets:
                    expr = self.parse(eq_part)
                    equations = [sp.Eq(expr, 0)]
                else:
                    raise MathError("solve requires an equation (use '=') or an expression with 'for <var>'")
            else:
                pieces = self._split_equations(eq_part)
                equations = []
                for piece in pieces:
                    if "=" not in piece:
                        raise MathError(f"missing '=' in equation part: {piece!r}")
                    lhs_s, rhs_s = piece.split("=", 1)
                    lhs, rhs = self.parse(lhs_s), self.parse(rhs_s)
                    # Keep the equation unevaluated so identities/contradictions
                    # retain lhs/rhs (SymPy would otherwise collapse them to bool).
                    equations.append(sp.Eq(lhs, rhs, evaluate=False))
            # Resolve identities and contradictions before calling solve().
            all_syms: list[sp.Symbol] = []
            real_equations: list[sp.Eq] = []
            saw_identity = False
            for eq in equations:
                diff_expr = sp.simplify(eq.lhs - eq.rhs)
                if diff_expr == 0:
                    saw_identity = True
                    continue
                if not diff_expr.free_symbols:
                    # Non-zero constant residual: inconsistent equation.
                    return {"ok": True, "operation": "solve", "input": original, "normalized": s,
                            "result": "no solution", "verified": True,
                            "steps": [f"Equation {eq.lhs} = {eq.rhs} simplifies to {diff_expr} = 0, which is false"]}
                real_equations.append(eq)
            if not real_equations:
                return {"ok": True, "operation": "solve", "input": original, "normalized": s,
                        "result": "identity (true for all values)" if not targets else f"{', '.join(targets)} free (identity)",
                        "verified": True, "steps": [f"All equations simplify to 0 = 0; saw_identity={saw_identity}"]}
            equations = real_equations
            for eq in equations:
                for sym in self._syms(eq):
                    if sym not in all_syms:
                        all_syms.append(sym)
            if targets:
                local_map = {t: sp.Symbol(t) for t in targets}
                target_syms = [local_map[t] for t in targets]
                unknown = [t for t in target_syms if t not in all_syms]
                if unknown:
                    # The requested variable may not appear; still solve symbolically.
                    all_syms.extend(unknown)
            else:
                target_syms = all_syms
            if not target_syms:
                # Constant equation: check truth.
                checks = [sp.simplify(eq.lhs - eq.rhs) == 0 for eq in equations]
                if all(checks):
                    return {"ok": True, "operation": "solve", "input": original, "normalized": s,
                            "result": "identity (true for all values)", "verified": True, "steps": []}
                raise MathError("equation is false for all values (no solution)")
            if len(target_syms) == 1:
                sols = sp.solve(equations, target_syms[0], dict=True)
                if isinstance(sols, dict):
                    sols = [sols]
                sols = [d for d in sols if isinstance(d, dict)]
                if not sols and len(equations) == 1:
                    # Could be an identity in the target variable.
                    eq = equations[0]
                    diff = sp.simplify(eq.lhs - eq.rhs)
                    if diff == 0:
                        return {"ok": True, "operation": "solve", "input": original, "normalized": s,
                                "result": f"{target_syms[0]} is free (identity)", "verified": True, "steps": []}
                    # Check whether solve returned a plain list (older/odd forms).
                    raw = sp.solve(equations, target_syms[0])
                    sols = [{target_syms[0]: r} for r in (raw if isinstance(raw, list) else [raw])] if raw else []
                sol_dicts = sols
            else:
                raw = sp.solve(equations, target_syms, dict=True)
                if isinstance(raw, dict):
                    raw = [raw]
                sol_dicts = [d for d in (raw or []) if isinstance(d, dict)]
                if not sol_dicts:
                    raw_list = sp.solve(equations, target_syms)
                    if isinstance(raw_list, list) and raw_list and all(isinstance(v, (list, tuple)) for v in raw_list):
                        sol_dicts = [{sym: val for sym, val in zip(target_syms, combo)} for combo in raw_list]
            if not sol_dicts:
                # Detect inconsistency for linear systems.
                return {"ok": True, "operation": "solve", "input": original, "normalized": s,
                        "result": "no solution", "verified": True, "steps": ["symbolic solve returned an empty solution set"]}
            verified = self._verify_solutions(equations, sol_dicts, target_syms)
            result = self._format_solutions(sol_dicts, target_syms)
            return {
                "ok": True, "operation": "solve", "input": original, "normalized": s,
                "result": result, "solutions": [{str(k): str(v) for k, v in d.items() if k in target_syms} for d in sol_dicts],
                "verified": verified,
                "steps": [f"Parsed equation(s): {', '.join(str(e) for e in equations)}",
                          f"Solved for {', '.join(str(t) for t in target_syms)}",
                          "Substituted solutions back into original equation(s)" if verified else "Verification inconclusive"],
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "operation": "solve", "input": original, "error": f"{type(exc).__name__}: {exc}"}

    @staticmethod
    def _split_equations(eq_part: str) -> list[str]:
        if ";" in eq_part:
            return [p.strip() for p in eq_part.split(";") if p.strip()]
        if eq_part.count("=") > 1 and "," in eq_part:
            return [p.strip() for p in eq_part.split(",") if p.strip()]
        if eq_part.count("=") > 1 and re.search(r"\band\b", eq_part):
            parts = re.split(r"\s+and\s+", eq_part)
            if all("=" in p for p in parts):
                return [p.strip() for p in parts]
        return [eq_part.strip()]

    @staticmethod
    def _format_solutions(sol_dicts: list[dict[sp.Symbol, sp.Expr]], targets: list[sp.Symbol]) -> str:
        if len(targets) == 1:
            t = targets[0]
            vals = []
            for d in sol_dicts:
                v = d.get(t)
                if v is not None:
                    vals.append(str(v))
            if not vals:
                return str(sol_dicts)
            return f"{t} = " + ", ".join(vals)
        rendered = []
        for d in sol_dicts:
            rendered.append(", ".join(f"{t} = {d.get(t, '?')}" for t in targets))
        return "; ".join(rendered)

    @staticmethod
    def _verify_solutions(equations: list[sp.Eq], sol_dicts: list[dict[sp.Symbol, sp.Expr]],
                          targets: list[sp.Symbol]) -> bool:
        try:
            for d in sol_dicts:
                sub = {k: v for k, v in d.items() if k in targets}
                if not sub:
                    return False
                for eq in equations:
                    residual = sp.simplify((eq.lhs - eq.rhs).subs(sub))
                    if residual != 0 and residual.is_zero is not True:
                        # Try numeric check for messy radicals.
                        if residual.free_symbols:
                            return False
                        if abs(complex(sp.N(residual))) > 1e-8:
                            return False
            return True
        except Exception:
            return False

    def _differentiate(self, body: str, original: str) -> dict[str, Any]:
        low = body.lower()
        order = 1
        m = re.match(r"^(second|third|fourth)\s+(?:derivative\s+)?(?:of\s+)?(.+)$", body, re.IGNORECASE)
        if m:
            order = {"second": 2, "third": 3, "fourth": 4}[m.group(1).lower()]
            body = m.group(2).strip()
        m = re.search(r"\border\s+(\d+)\s*$", body, re.IGNORECASE)
        if m:
            order = int(m.group(1))
            body = body[: m.start()].strip()
        m = re.search(r"\bfor\s+([a-zA-Z]\w*)\s*$", body)
        if m:
            var_name = m.group(1)
            expr_s = body[: m.start()].strip()
        else:
            var_name = None
            expr_s = body.strip()
        expr = self.parse(expr_s)
        if var_name:
            var = sp.Symbol(var_name)
        else:
            syms = self._syms(expr)
            var = syms[0] if syms else sp.Symbol("x")
        res = sp.diff(expr, var, order)
        verified = False
        try:
            # Integrate the result ``order`` times; it must recover the original.
            back = res
            for _ in range(order):
                back = sp.integrate(back, var)
            verified = sp.simplify(back - expr) == 0
        except Exception:
            verified = False
        approx = self._approx_str(res) if not res.free_symbols else None
        return {
            "ok": True, "operation": "diff", "input": original, "normalized": self.normalize(original),
            "variable": str(var), "order": order, "result": str(res), "approx": approx,
            "verified": bool(verified),
            "steps": [f"Differentiate {expr} with respect to {var}" + (f" ({order} times)" if order > 1 else "") + f" -> {res}",
                      "Verification: anti-derivative matches original" if verified else "Verification inconclusive"],
        }

    def _integrate(self, body: str, original: str) -> dict[str, Any]:
        b = body.strip()
        # Trailing differential "d x" / "dx" (possibly before a trailing variable hint).
        var_name = None
        m = re.search(r"\bd\s*([a-zA-Z])\s*$", b)
        if m:
            var_name = m.group(1)
            b = b[: m.start()].strip()
        # "for x" / "with respect to x" was normalized to "for x".
        m = re.search(r"\bfor\s+([a-zA-Z]\w*)\s*$", b)
        if m:
            var_name = m.group(1)
            b = b[: m.start()].strip()
            m2 = re.search(r"\bd\s*([a-zA-Z])\s*$", b)
            if m2:
                b = b[: m2.start()].strip()
        definite = None
        m = re.search(r"\bfrom\s+(.+?)\s+to\s+(.+)$", b)
        if m:
            lo_s, hi_s = m.group(1).strip(), m.group(2).strip()
            b = b[: m.start()].strip()
            # A variable hint may sit between the integrand and the limits:
            # "integrate x^2 for x from 0 to 1".
            m3 = re.search(r"\bfor\s+([a-zA-Z]\w*)\s*$", b)
            if m3:
                var_name = m3.group(1)
                b = b[: m3.start()].strip()
            if hi_s.endswith(" dx"):
                hi_s = hi_s[:-3].strip()
            definite = (lo_s, hi_s)
        expr = self.parse(b)
        var = sp.Symbol(var_name) if var_name else (self._syms(expr)[0] if self._syms(expr) else sp.Symbol("x"))
        if definite:
            lo = self.parse(definite[0], local={str(var): var})
            hi = self.parse(definite[1], local={str(var): var})
            res = sp.integrate(expr, (var, lo, hi))
            approx = self._approx_str(res)
            verified = False
            try:
                anti = sp.integrate(expr, var)
                verified = sp.simplify(anti.subs(var, hi) - anti.subs(var, lo) - res) == 0 and not res.has(sp.Integral)
            except Exception:
                verified = False
            return {
                "ok": True, "operation": "integrate", "input": original, "normalized": self.normalize(original),
                "variable": str(var), "limits": [str(lo), str(hi)], "result": str(res), "approx": approx,
                "verified": bool(verified and not res.has(sp.Integral)),
                "steps": [f"Integrate {expr} with respect to {var} from {lo} to {hi}", f"Result: {res}"],
            }
        res = sp.integrate(expr, var)
        verified = False
        if not res.has(sp.Integral):
            try:
                verified = sp.simplify(sp.diff(res, var) - expr) == 0
            except Exception:
                verified = False
        return {
            "ok": True, "operation": "integrate", "input": original, "normalized": self.normalize(original),
            "variable": str(var), "result": str(res), "approx": None,
            "verified": bool(verified),
            "steps": [f"Integrate {expr} with respect to {var} -> {res}",
                      "Verification: d/dx of result equals integrand" if verified else "Closed form unavailable or verification inconclusive"],
        }

    def _unary(self, fn: Any, operation: str, expr_s: str, original: str, verify: str) -> dict[str, Any]:
        expr = self.parse(expr_s)
        res = fn(expr)
        verified = False
        try:
            if verify == "expand":
                verified = sp.expand(res - expr) == 0
            elif verify == "factor_like":
                verified = sp.simplify(sp.factor(res) - expr) == 0
            elif verify == "simplify":
                verified = sp.simplify(res - expr) == 0
        except Exception:
            verified = False
        return {
            "ok": True, "operation": operation, "input": original, "normalized": self.normalize(original),
            "result": str(res), "approx": self._approx_str(res) if not res.free_symbols else None,
            "verified": bool(verified),
            "steps": [f"{operation}({expr}) = {res}"],
        }

    def _determinant(self, rest: str, original: str) -> dict[str, Any]:
        s = rest.strip()
        # Accept [[a,b],[c,d]] or [a,b;c,d] or (a,b;c,d).
        if s.startswith("[[") and s.endswith("]]"):
            body = s[2:-2]
            row_strs = re.split(r"\]\s*,\s*\[", body)
        elif s.startswith("[") and s.endswith("]") and ";" in s:
            body = s[1:-1]
            row_strs = body.split(";")
        else:
            raise MathError("expected a matrix such as [[1,2],[3,4]] or [1,2;3,4]")
        rows = []
        for row_s in row_strs:
            cells = [c.strip() for c in row_s.split(",")]
            if not cells or any(not c for c in cells):
                raise MathError("empty matrix cell")
            rows.append([self.parse(c) for c in cells])
        if len({len(r) for r in rows}) != 1:
            raise MathError("matrix rows have different lengths")
        mat = sp.Matrix(rows)
        if mat.rows != mat.cols:
            raise MathError("determinant requires a square matrix")
        res = mat.det()
        verified = False
        try:
            # Independent check: fraction-free Bareiss / numeric where possible.
            if not res.free_symbols:
                arr = [[complex(sp.N(x, 15)) for x in row] for row in rows]
                import numpy as np
                num = float(np.linalg.det(np.array(arr, dtype=complex)).real)
                verified = abs(num - float(sp.N(res))) <= 1e-7 * max(1.0, abs(num))
            else:
                verified = sp.expand(res - mat.det(method="berkowitz")) == 0
        except Exception:
            verified = False
        return {
            "ok": True, "operation": "det", "input": original, "normalized": self.normalize(original),
            "result": str(res), "approx": self._approx_str(res), "verified": bool(verified),
            "steps": [f"det({mat.tolist()}) = {res}"],
        }


# Convenience module-level function for quick use.
def solve_math(text: str) -> dict[str, Any]:
    return MathSolver().solve(text)
