"""System-2 deep thinker: decompose, gather evidence, multi-path reasoning, critic, synthesize.

Bounded, CPU-only, no external LLM. Uses CausalHypergraph + LogicEngine + MathSolver.
"""
from __future__ import annotations

import re
from typing import Any

from ..memory.text import normalize_space, relation_display, tokenize
from .math_solver import MathSolver

_INVALID_PARTS = {"none", "null", "undefined", "nil", "nan"}


def _valid_part(value: Any, min_chars: int = 3) -> bool:
    if value is None:
        return False
    text = normalize_space(str(value))
    if not text or text.lower() in _INVALID_PARTS:
        return False
    if len(text) < min_chars:
        return False
    return any(ch.isalnum() for ch in text)


def _claim_statement(claim: dict[str, Any]) -> str:
    subject = claim.get("subject")
    relation = claim.get("relation")
    obj = claim.get("object")
    if not (_valid_part(subject) and _valid_part(relation) and _valid_part(obj)):
        return ""
    if normalize_space(str(subject)).lower() == normalize_space(str(obj)).lower():
        return ""
    return f"{normalize_space(str(subject))} {relation_display(str(relation).strip().lower().replace(' ', '_'))} {normalize_space(str(obj))}"


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    text = normalize_space(str(value))
    if not text or text.lower() in _INVALID_PARTS:
        return ""
    if re.search(r"\b(?:none|null|undefined)\b", text, flags=re.IGNORECASE):
        return ""
    return text


def _uniq(items: list[str], limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        x = normalize_space(str(x or ""))
        k = x.lower()
        if not x or k in seen:
            continue
        seen.add(k)
        out.append(x)
        if len(out) >= limit:
            break
    return out


class System2Thinker:
    def __init__(self, hg: Any, logic: Any, math_solver: MathSolver | None = None, hebbian: Any = None):
        self.hg = hg
        self.logic = logic
        self.math = math_solver or MathSolver()
        self.hebbian = hebbian

    def decompose(self, question: str) -> list[str]:
        q = normalize_space(question)
        toks = [t for t in tokenize(q)[:16] if len(t) > 2]
        focus = " ".join(toks[:6]) or q
        return [
            f"What are the core facts or definitions relevant to: {focus}?",
            f"What causes or mechanisms explain: {focus}?",
            f"What constraints, risks, or contradictions apply to: {focus}?",
            f"What practical conclusion or decision follows for: {focus}?",
        ][:4]

    def _gather_evidence(self, query: str, *, limit: int = 8) -> dict[str, Any]:
        q = normalize_space(query)
        evidence: dict[str, Any] = {"query": q, "claims": [], "causal": [], "logic": None, "math": None, "concepts": [], "associations": []}
        # search by the subquery itself, then by a compact focus query for better recall
        claims = []
        try:
            claims = list(self.hg.search_claims(q, limit=limit) or [])
        except Exception:
            claims = []
        toks = [t for t in tokenize(q)[:12] if len(t) > 2]
        focus = " ".join(toks[:6]).strip()
        if focus and focus.lower() != q.lower():
            try:
                more = list(self.hg.search_claims(focus, limit=limit) or [])
            except Exception:
                more = []
            seen = {(c.get("subject"), c.get("relation"), c.get("object")) for c in claims}
            for c in more:
                k = (c.get("subject"), c.get("relation"), c.get("object"))
                if k in seen:
                    continue
                seen.add(k)
                claims.append(c)
        claims = [c for c in claims if isinstance(c, dict) and _claim_statement(c)]
        evidence["claims"] = claims[:limit]

        subjects: list[str] = []
        for c in claims[:3]:
            subj = c.get("subject")
            if _valid_part(subj):
                subjects.append(normalize_space(str(subj)))
        for s in _uniq(subjects, 2):
            try:
                chains = self.hg.causal_closure(s, max_depth=3, min_confidence=0.0, causal_only=True)[:4]
                evidence["causal"].extend(ch for ch in chains if isinstance(ch, dict))
            except Exception:
                pass

        toks = set(tokenize(q)[:10])
        concept_hits = []
        for node in list(getattr(self.hg, "nodes", {}).values())[-1500:]:
            if node.get("kind") not in {"concept", "entity", "math_concept"}:
                continue
            label = normalize_space(str(node.get("label") or ""))
            if not _valid_part(label):
                continue
            lt = set(tokenize(label)[:8])
            if toks and (toks & lt):
                concept_hits.append({"label": label, "kind": node.get("kind"), "overlap": len(toks & lt)})
        concept_hits.sort(key=lambda x: (-x["overlap"], x["label"]))
        evidence["concepts"] = concept_hits[:6]

        try:
            if claims:
                stmt = claims[0].get("statement") or claims[0].get("sentence") or ""
                if stmt:
                    evidence["logic"] = self.logic.entails(stmt, auto_chain=True)
        except Exception as exc:
            evidence["logic"] = {"proved": False, "error": str(exc)}

        try:
            mr = self.math.solve(q)
            if mr.get("ok"):
                evidence["math"] = mr
        except Exception:
            pass
        return evidence

    @staticmethod
    def _causal_chain_point(ch: dict[str, Any]) -> str:
        """Format a causal chain into a valid triple point (never 'None ... None')."""
        subject = normalize_space(str(ch.get("subject") or ""))
        relation = normalize_space(str(ch.get("relation") or ""))
        obj = normalize_space(str(ch.get("object") or ""))
        path = ch.get("path") if isinstance(ch.get("path"), list) else []
        if (not _valid_part(subject) or not _valid_part(relation) or not _valid_part(obj)) and len(path) >= 3:
            subject = normalize_space(str(path[0] or ""))
            obj = normalize_space(str(path[-1] or ""))
            if not relation:
                relation = normalize_space(str(ch.get("relation") or ""))
        conf = float(ch.get("confidence", 0.0) or 0.0)
        if not (_valid_part(subject) and _valid_part(relation) and _valid_part(obj)):
            label = normalize_space(str(ch.get("label") or ""))
            if _valid_part(label):
                return f"{label} (causal link, conf={conf:.2f})"
            return ""
        if subject.lower() == obj.lower():
            return ""
        relation_text = relation_display(relation.strip().lower().replace(" ", "_"))
        return f"{subject} {relation_text} {obj} (conf={conf:.2f})"

    def _path_empirical(self, question: str, ev: dict[str, Any]) -> dict[str, Any]:
        claims = ev.get("claims") or []
        points: list[str] = []
        for c in claims[:4]:
            if not isinstance(c, dict):
                continue
            stmt = _claim_statement(c)
            if not stmt:
                stmt = _safe_text(c.get("sentence") or c.get("statement") or "")
            if stmt and stmt not in points:
                points.append(stmt)
        if not points:
            points = [f"No direct learned claims were found for '{question}'."]
        conf = min(0.9, 0.35 + 0.1 * len(points))
        return {"name": "empirical", "confidence": round(conf, 3), "points": points, "conclusion": points[0]}

    def _path_causal(self, question: str, ev: dict[str, Any]) -> dict[str, Any]:
        chains = ev.get("causal") or []
        points: list[str] = []
        for ch in chains[:4]:
            if not isinstance(ch, dict):
                continue
            point = self._causal_chain_point(ch)
            if point and point not in points:
                points.append(point)
        if not points:
            for c in (ev.get("claims") or [])[:2]:
                if not isinstance(c, dict):
                    continue
                stmt = _claim_statement(c)
                if stmt and stmt not in points:
                    points.append(stmt)
        if not points:
            points = [f"Causal evidence is limited for '{question}'."]
        conf = min(0.88, 0.3 + 0.12 * len(points))
        conclusion = points[-1] if points else "No causal conclusion."
        return {"name": "causal", "confidence": round(conf, 3), "points": points, "conclusion": conclusion}

    def _path_formal(self, question: str, ev: dict[str, Any]) -> dict[str, Any]:
        points: list[str] = []
        logic = ev.get("logic") or {}
        math = ev.get("math") or {}
        if logic.get("proved"):
            goal = _safe_text(logic.get("goal")) or "goal"
            points.append(f"Logic proof supports: {goal} (confidence={float(logic.get('confidence',0.0)):.2f})")
            for step in (logic.get("proof") or [])[:3]:
                text = _safe_text(step)
                if text:
                    points.append(f"Proof step: {text}")
        else:
            points.append("No formal logical proof was found in the current knowledge base.")
        if math:
            expr = _safe_text(math.get("expr")) or "expression"
            exact = _safe_text(math.get("exact")) or "result"
            kind = _safe_text(math.get("kind")) or "math"
            points.append(f"Math solver: {expr} = {exact} ({kind})")
        concept_labels = [
            normalize_space(str(c.get("label") or ""))
            for c in (ev.get("concepts") or [])[:5]
            if isinstance(c, dict) and _valid_part(c.get("label"))
        ]
        if concept_labels:
            points.append("Relevant concepts: " + ", ".join(concept_labels))
        conf = 0.25 + (0.25 if logic.get("proved") else 0.0) + (0.2 if math else 0.0)
        return {"name": "formal", "confidence": round(min(0.92, conf), 3), "points": points, "conclusion": points[0]}

    def _critic(self, paths: list[dict[str, Any]]) -> dict[str, Any]:
        contradictions: list[dict[str, Any]] = []
        opposites = {("causes", "prevents"), ("increases", "reduces"), ("enables", "blocks"), ("improves", "worsens")}
        norm_opposites = set()
        for a, b in opposites:
            norm_opposites.add((a, b))
            norm_opposites.add((b, a))
        seen = []
        for p in paths:
            for point in p.get("points", []):
                m = re.match(r"^\s*(.+?)\s+(causes|prevents|increases|reduces|enables|blocks|improves|worsens)\s+(.+?)(?:\s+\(conf=|$)", str(point), re.IGNORECASE)
                if m:
                    seen.append((p["name"], m.group(1).lower().strip(), m.group(2).lower().strip(), m.group(3).lower().strip()))
        for i in range(len(seen)):
            for j in range(i + 1, len(seen)):
                p1, s1, r1, o1 = seen[i]
                p2, s2, r2, o2 = seen[j]
                if p1 == p2:
                    continue
                if s1 == s2 and o1 == o2 and (r1, r2) in norm_opposites:
                    contradictions.append({
                        "type": "relation_conflict",
                        "a": {"path": p1, "claim": f"{s1} {r1} {o1}"},
                        "b": {"path": p2, "claim": f"{s2} {r2} {o2}"},
                        "severity": "high",
                    })
        confs = [float(p.get("confidence", 0.0)) for p in paths]
        if confs and (max(confs) - min(confs) > 0.45):
            contradictions.append({"type": "confidence_gap", "detail": "Reasoning paths disagree strongly in confidence.", "severity": "medium"})
        total_points = sum(len(p.get("points", [])) for p in paths)
        if total_points < 4:
            contradictions.append({"type": "evidence_gap", "detail": "Evidence is sparse; answer should be treated as tentative.", "severity": "medium"})
        return {"ok": True, "contradictions": contradictions, "contradiction_count": len(contradictions)}

    def synthesize(self, question: str, subquestions: list[str], evidence: list[dict[str, Any]], paths: list[dict[str, Any]], critique: dict[str, Any]) -> dict[str, Any]:
        ranked = sorted(paths, key=lambda p: (float(p.get("confidence", 0.0)), len(p.get("points", []))), reverse=True)
        best = ranked[0] if ranked else {"name": "none", "conclusion": "No conclusion.", "points": [], "confidence": 0.0}
        support: list[str] = []
        for p in ranked[:2]:
            for pt in p.get("points", [])[:2]:
                clean = _safe_text(pt)
                if clean and clean not in support:
                    support.append(clean)
        contradictions = critique.get("contradictions") or []
        caveats: list[str] = []
        for c in contradictions[:3]:
            if c.get("type") == "relation_conflict":
                caveats.append(f"Conflict: {c['a']['claim']} vs {c['b']['claim']}")
            else:
                caveats.append(str(c.get("detail") or c.get("type")))
        if not caveats:
            caveats.append("No direct contradiction detected by bounded critic.")

        conclusion_text = _safe_text(best.get("conclusion")) or "Insufficient evidence."
        answer_lines = [
            f"Question: {question}",
            f"Best path: {best.get('name')} (confidence={float(best.get('confidence',0.0)):.2f})",
            "Conclusion: " + conclusion_text,
        ]
        if support:
            answer_lines.append("Evidence:")
            for s in support[:5]:
                answer_lines.append(f"- {s}")
        answer_lines.append("Caveats:")
        for cv in caveats[:4]:
            answer_lines.append(f"- {cv}")
        return {
            "best_path": best.get("name"),
            "confidence": float(best.get("confidence", 0.0)),
            "conclusion": conclusion_text,
            "support": support[:6],
            "caveats": caveats[:4],
            "answer": "\n".join(answer_lines),
        }

    def think(self, question: str, *, context: dict[str, Any] | None = None) -> dict[str, Any]:
        question = normalize_space(question)
        subquestions = self.decompose(question)
        # gather evidence for each subquestion separately (required), then also main question
        evidence = [self._gather_evidence(sq, limit=6) for sq in subquestions]
        evidence.append(self._gather_evidence(question, limit=8))
        agg: dict[str, Any] = {"claims": [], "causal": [], "logic": None, "math": None, "concepts": []}
        seen_claims: set[tuple[Any, Any, Any]] = set()
        for ev in evidence:
            for c in ev.get("claims") or []:
                k = (c.get("subject"), c.get("relation"), c.get("object"))
                if k in seen_claims:
                    continue
                seen_claims.add(k)
                agg["claims"].append(c)
            agg["causal"].extend(ev.get("causal") or [])
            if not agg["logic"] and ev.get("logic"):
                agg["logic"] = ev.get("logic")
            if not agg["math"] and ev.get("math"):
                agg["math"] = ev.get("math")
            agg["concepts"].extend(ev.get("concepts") or [])
        seen: set[str] = set()
        concepts = []
        for c in agg["concepts"]:
            k = str(c.get("label") or "")
            if not k or k in seen:
                continue
            seen.add(k)
            concepts.append(c)
        agg["concepts"] = concepts[:8]

        paths = [
            self._path_empirical(question, agg),
            self._path_causal(question, agg),
            self._path_formal(question, agg),
        ]
        critique = self._critic(paths)
        synthesis = self.synthesize(question, subquestions, evidence, paths, critique)
        return {
            "ok": True,
            "question": question,
            "subquestions": subquestions,
            "evidence": evidence,
            "paths": paths,
            "critique": critique,
            "synthesis": synthesis,
            "verification_kind": "bounded_system2_heuristic",
        }
