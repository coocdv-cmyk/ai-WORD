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

    # ------------------------------------------------------------- rule mining
    def mine_from_hypergraph(self, hg: Any, *, min_support: int = 2,
                             max_rules: int = 50) -> dict[str, Any]:
        """Inductively mine bounded Horn rules from repeated causal/relational chains.

        Heuristic chain mining: A -r1-> B and B -r2-> C repeated across entities
        yields a Horn rule: (A r1 B & B r2 C) -> (A r2 C), with confidence from support.
        """
        raw_edges = getattr(hg, "edges", []) or []
        if isinstance(raw_edges, dict):
            edge_list = list(raw_edges.values())
        else:
            edge_list = list(raw_edges)
        nodes = getattr(hg, "nodes", {}) or {}

        def node_label(node_id: str) -> str:
            n = nodes.get(node_id) or {}
            return _norm(str(n.get("label") or node_id))

        def edge_endpoints(e: dict[str, Any]) -> tuple[str, str]:
            src = e.get("source")
            dst = e.get("target")
            if not src:
                srcs = e.get("sources") or []
                src = srcs[0] if isinstance(srcs, list) and srcs else ""
            if not dst:
                dsts = e.get("targets") or []
                dst = dsts[0] if isinstance(dsts, list) and dsts else ""
            return str(src or ""), str(dst or "")

        # normalize edges
        norm_edges: list[dict[str, Any]] = []
        for e in edge_list:
            if not isinstance(e, dict):
                continue
            rel = str(e.get("relation") or "").strip().lower()
            src, dst = edge_endpoints(e)
            if not rel or not src or not dst:
                continue
            norm_edges.append({
                "source": src, "target": dst, "relation": rel,
                "confidence": float(e.get("confidence", 0.5) or 0.5),
            })

        out_by_src: dict[str, list[dict[str, Any]]] = {}
        for e in norm_edges:
            out_by_src.setdefault(e["source"], []).append(e)

        meaningful = {
            "causes", "leads_to", "enables", "prevents", "improves", "reduces", "increases",
            "depends_on", "requires", "supports", "affects", "produces", "results_in", "yields",
            "caused_by", "trigger", "triggers",
        }

        pair_support: dict[tuple[str, str], dict[str, Any]] = {}
        for e1 in norm_edges:
            r1 = e1["relation"]
            if r1 not in meaningful:
                continue
            src, mid = e1["source"], e1["target"]
            for e2 in out_by_src.get(mid, [])[:30]:
                r2 = e2["relation"]
                dst = e2["target"]
                if r2 not in meaningful or dst == src:
                    continue
                k = (r1, r2)
                rec = pair_support.setdefault(k, {"count": 0, "examples": [], "conf_sum": 0.0})
                rec["count"] += 1
                rec["conf_sum"] += min(e1["confidence"], e2["confidence"])
                if len(rec["examples"]) < 3:
                    rec["examples"].append({
                        "a": node_label(src), "b": node_label(mid), "c": node_label(dst),
                        "r1": r1, "r2": r2,
                    })

        mined: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for (r1, r2), rec in sorted(pair_support.items(), key=lambda kv: (-kv[1]["count"], -kv[1]["conf_sum"])):
            if rec["count"] < min_support:
                continue
            ex = rec["examples"][0]
            a, b, c = ex["a"], ex["b"], ex["c"]
            ant1 = f"{a} {r1} {b}"
            ant2 = f"{b} {r2} {c}"
            cons = f"{a} {r2} {c}"
            sig = (_key(ant1), _key(ant2), _key(cons))
            if sig in seen:
                continue
            seen.add(sig)
            conf = max(0.35, min(0.9, (rec["conf_sum"] / max(1, rec["count"])) * 0.9))
            try:
                rule = self.add_rule([ant1, ant2], cons, confidence=conf, source="inductive_hypergraph")
            except Exception:
                continue
            mined.append({
                "antecedents": rule["antecedents"],
                "consequent": rule["consequent"],
                "confidence": rule["confidence"],
                "support": rec["count"],
                "relations": [r1, r2],
                "examples": rec["examples"][:2],
            })
            if len(mined) >= max_rules:
                break

        # add mined examples as facts so forward_chain can use them
        for ex_rule in mined[:max_rules]:
            for ex in ex_rule.get("examples", [])[:1]:
                self.add_fact(f"{ex['a']} {ex['r1']} {ex['b']}", confidence=0.7, source="hypergraph")
                self.add_fact(f"{ex['b']} {ex['r2']} {ex['c']}", confidence=0.7, source="hypergraph")
        derived = self.forward_chain() if mined else 0
        return {"ok": True, "mined_rules": len(mined), "derived_facts": derived, "rules": mined[:20], "total_rules": len(self.rules)}

