"""Propositional logic: definite Horn clauses with forward chaining and proofs."""

from __future__ import annotations

import re
from typing import Any


def _norm(prop: str) -> str:
    prop = re.sub(r"\s+", " ", prop or "").strip().strip(".؟?;")
    return prop


def _key(prop: str) -> str:
    return _norm(prop).lower()


def _split_antecedents(text: str) -> list[str]:
    text = text.strip()
    parts = re.split(r"\s*(?:&|∧|\band\b)\s*", text, flags=re.IGNORECASE)
    return [_norm(p) for p in parts if _norm(p)]


class LogicEngine:
    def __init__(self) -> None:
        self.facts: dict[str, dict[str, Any]] = {}
        self.rules: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ input
    def add_fact(self, prop: str, confidence: float = 1.0, source: str = "given") -> str:
        key = _key(prop)
        if not key:
            return ""
        display = _norm(prop)
        existing = self.facts.get(key)
        conf = float(max(0.0, min(1.0, confidence)))
        if existing is None or conf > existing["confidence"]:
            self.facts[key] = {
                "prop": display,
                "confidence": conf,
                "proof": None,
                "source": source,
            }
        return display

    def add_rule(self, antecedents: list[str], consequent: str, confidence: float = 1.0,
                 source: str = "given") -> dict[str, Any]:
        ants = [_norm(a) for a in antecedents if _norm(a)]
        cons = _norm(consequent)
        if not ants or not cons:
            raise ValueError("rule requires antecedents and a consequent")
        rule = {
            "antecedents": ants,
            "consequent": cons,
            "confidence": float(max(0.0, min(1.0, confidence))),
            "source": source,
        }
        self.rules.append(rule)
        return rule

    def parse_rule(self, text: str, confidence: float = 1.0) -> dict[str, Any]:
        """Parse 'A & B -> C', 'if A and B then C', or 'إذا A و B فإن C'."""
        s = _norm(text)
        s = s.replace("→", "->").replace("⟹", "->").replace("⇒", "->").replace("=>", "->")
        m = re.match(r"^(?:if|when)\s+(.+?)\s*,?\s*then\s+(.+)$", s, re.IGNORECASE)
        if not m:
            m = re.match(r"^إذا\s+(.+?)\s*(?:،|,)?\s*فإن\s+(.+)$", s)
            if m:
                ants = [a for a in re.split(r"\s+و\s+|\s*،\s*|\s*,\s*", m.group(1)) if _norm(a)]
                return self.add_rule(ants, m.group(2), confidence)
        if not m:
            m = re.match(r"^(.+?)\s*->\s*(.+)$", s)
        if not m:
            raise ValueError(f"cannot parse rule: {text!r} (use 'A & B -> C')")
        return self.add_rule(_split_antecedents(m.group(1)), m.group(2), confidence)

    def load_rules(self, lines: list[str], confidence: float = 1.0) -> int:
        n = 0
        for line in lines:
            line = (line or "").strip()
            if not line or line.startswith("#"):
                continue
            self.parse_rule(line, confidence=confidence)
            n += 1
        return n

    # ------------------------------------------------------------------ inference
    def forward_chain(self, max_iterations: int = 500) -> int:
        derived_total = 0
        for _ in range(max_iterations):
            changed = False
            for rule in self.rules:
                ant_keys = [_key(a) for a in rule["antecedents"]]
                if not all(k in self.facts for k in ant_keys):
                    continue
                cons_key = _key(rule["consequent"])
                # Noisy-AND: derived confidence is the product of the rule confidence
                # and every antecedent's confidence (0.9 fact + 0.5 rule -> 0.45).
                conf = float(rule["confidence"])
                for k in ant_keys:
                    conf *= float(self.facts[k]["confidence"])
                conf = float(max(0.0, min(1.0, conf)))
                existing = self.facts.get(cons_key)
                if existing is not None and existing["confidence"] >= conf:
                    continue
                self.facts[cons_key] = {
                    "prop": rule["consequent"],
                    "confidence": float(conf),
                    "proof": {
                        "type": "rule",
                        "rule": rule,
                        "antecedents": [self.facts[k]["prop"] for k in ant_keys],
                        "antecedent_keys": ant_keys,
                    },
                    "source": "derived",
                }
                changed = True
                derived_total += 1
            if not changed:
                break
        return derived_total

    def explain(self, goal: str) -> list[str]:
        key = _key(goal)
        steps: list[str] = []
        seen_steps: set[str] = set()
        visiting: set[str] = set()

        def visit(k: str, depth: int = 0) -> None:
            if k in visiting or depth > 64:
                return
            fact = self.facts.get(k)
            if fact is None:
                return
            visiting.add(k)
            proof = fact.get("proof")
            if proof is None:
                text = f"{fact['prop']} (fact, confidence={fact['confidence']:.2f})"
            else:
                for ak in proof["antecedent_keys"]:
                    visit(ak, depth + 1)
                rule = proof["rule"]
                text = (f"{' & '.join(rule['antecedents'])} -> {rule['consequent']} "
                        f"(rule, derived {fact['prop']}, confidence={fact['confidence']:.2f})")
            visiting.discard(k)
            if text not in seen_steps:
                seen_steps.add(text)
                steps.append(text)

        visit(key)
        return steps

    def entails(self, goal: str, auto_chain: bool = True) -> dict[str, Any]:
        if auto_chain:
            self.forward_chain()
        key = _key(goal)
        fact = self.facts.get(key)
        if fact is None:
            return {"proved": False, "goal": _norm(goal), "confidence": 0.0, "proof": [], "fact_count": len(self.facts)}
        return {
            "proved": True,
            "goal": fact["prop"],
            "confidence": float(fact["confidence"]),
            "proof": self.explain(goal),
            "fact_count": len(self.facts),
        }
