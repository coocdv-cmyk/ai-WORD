"""First-principles invention loop.

    decompose -> cross-domain analogies -> competing candidates -> sandboxed
    verification -> adversarial critique -> select -> permanent skill module

The engine is deliberately transparent: it uses a compositional expression
grammar and executable verification rather than claiming unverifiable
"superintelligence".  Every installed skill carries its examples, invariants
and verification report, and can be re-run at any time in the sandbox.
"""

from __future__ import annotations

import time
from typing import Any

from ..skills.registry import SkillRegistry
from ..utils import utc_now
from .synthesizer import ProgramSynthesizer, public_task
from .verifier import Verifier

_ANALOGIES = {
    "list_number": {
        "domain": "signal_processing",
        "principle": "A list is a discrete signal: predicates are selective filters, transforms are amplifiers, and aggregation is integration.",
        "transfer": "Enumerate filter -> map -> reduce pipelines and sort/unique canonicalisations.",
    },
    "list_list": {
        "domain": "information_theory",
        "principle": "List transformations are canonicalisations: set semantics remove duplicate entropy, sorting imposes a total order.",
        "transfer": "Compose filter/map with sorted, reversed and deduplicated canonical forms.",
    },
    "number_number": {
        "domain": "algebraic_circuits",
        "principle": "Every unary numeric program is a circuit of primitive gates (abs, shift, increment, multiply) whose shortest realisation is preferred.",
        "transfer": "Enumerate gate compositions bottom-up and keep the shortest expression per observable behaviour.",
    },
    "string": {
        "domain": "formal_language_theory",
        "principle": "Strings form a free monoid; reversal, case folding, counting and filtering are monoid homomorphisms or regular transductions.",
        "transfer": "Combine monoid operations, character predicates and fold counts.",
    },
    "binary": {
        "domain": "universal_algebra",
        "principle": "A two-argument function is an operation table constrained by symmetry, order and composition laws.",
        "transfer": "Probe algebraic operations (sum, difference, product, extremum, gcd) and list/string combinators.",
    },
}


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        if not value:
            return "list[?]"
        inner = sorted({_type_name(v) for v in value})
        return f"list[{'|'.join(inner)}]"
    return type(value).__name__


def summary(task: dict[str, Any]) -> dict[str, Any]:
    examples = task["examples"]
    in_types = []
    for pos in range(len(task["args_names"])):
        vals = [ex["args"][pos] for ex in examples]
        types = sorted({_type_name(v) for v in vals})
        in_types.append(types[0] if len(types) == 1 else "|".join(types))
    out_types = sorted({_type_name(ex["expected"]) for ex in examples})
    return {
        "name": task["name"],
        "args": list(task["args_names"]),
        "input_types": in_types,
        "output_type": out_types[0] if len(out_types) == 1 else "|".join(out_types),
        "examples": len(examples),
    }


class FirstPrinciplesEngine:
    def __init__(self, hypergraph: Any, hdc: Any, hebbian: Any, skills: SkillRegistry,
                 verifier: Verifier | None = None, synthesizer: ProgramSynthesizer | None = None):
        self.hg = hypergraph
        self.hdc = hdc
        self.hebbian = hebbian
        self.skills = skills
        self.verifier = verifier or Verifier()
        self.synth = synthesizer or ProgramSynthesizer()

    # ------------------------------------------------------------------ decomposition
    def decompose(self, task: dict[str, Any]) -> dict[str, Any]:
        s = summary(task)
        examples = task["examples"]
        features: list[str] = []
        in_types = s["input_types"]
        out_type = s["output_type"]
        if len(in_types) == 1 and in_types[0].startswith("list[") and out_type in ("int", "float"):
            features.append("list_number")
        if len(in_types) == 1 and in_types[0].startswith("list[") and out_type.startswith("list["):
            features.append("list_list")
        if len(in_types) == 1 and in_types[0] in ("int", "float") and out_type in ("int", "float", "bool"):
            features.append("number_number")
        if len(in_types) == 1 and in_types[0] == "str":
            features.append("string")
        if len(in_types) == 2:
            features.append("binary")
        if not features:
            features.append("number_number")

        analogies = [dict(key=k, **_ANALOGIES[k]) for k in features if k in _ANALOGIES]
        memory_analogies: list[dict[str, Any]] = []
        query = f"{task['name']} {task['description']} {' '.join(type(ex['expected']).__name__ for ex in examples)}"
        try:
            for node, sim in self.hg.search_hdc(query, limit=4, kinds=("skill", "concept"), min_similarity=0.08):
                if node["label"].startswith("language:"):
                    continue
                memory_analogies.append({"label": node["label"], "kind": node["kind"], "similarity": round(sim, 4)})
        except Exception:
            pass
        values_preview = []
        for pos, name in enumerate(task["args_names"]):
            seen: list[Any] = []
            for ex in examples:
                val = ex["args"][pos]
                if val not in seen and len(seen) < 4:
                    seen.append(val)
            values_preview.append({"name": name, "type": in_types[pos], "observed": seen})

        return {
            "problem": task["name"],
            "description": task["description"],
            "unknown": f"function {task['name']}({', '.join(task['args_names'])}) -> {out_type}",
            "known_inputs": values_preview,
            "known_constraints": {
                "arity": len(task["args_names"]),
                "output_type": out_type,
                "checks": task["checks"],
                "invariants": task["properties"],
                "examples": len(examples),
            },
            "invariants": list(task["properties"]),
            "analogies": analogies,
            "memory_analogies": memory_analogies,
            "method": "observational-equivalence enumeration over a compositional grammar, then sandboxed adversarial verification",
        }

    # ------------------------------------------------------------------ invention
    def invent(self, spec: dict[str, Any], register: bool = True, timeout: float = 5.0,
               max_probes: int = 16) -> dict[str, Any]:
        t0 = time.perf_counter()
        task, candidates = self.synth.generate(spec)
        decomposition = self.decompose(task)
        notes: list[str] = []
        if len(task["examples"]) < 3:
            notes.append("specification has fewer than 3 examples; result may be underdetermined")
        if not task["description"]:
            notes.append("no natural-language description supplied; synthesis relies only on examples and invariants")
        if not task["properties"]:
            notes.append("no invariants declared; add properties such as sorted/permutation/idempotent to strengthen verification")

        result: dict[str, Any] = {
            "status": "no_candidate",
            "skill": None,
            "selected": None,
            "candidates": [],
            "decomposition": decomposition,
            "notes": notes,
            "timestamp": utc_now(),
            "elapsed_s": 0.0,
        }
        if not candidates:
            notes.append("no expression in the grammar matched all examples")
            result["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return result

        evaluated: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            report = self.verifier.verify_task(task, cand["code"], timeout=timeout, max_probes=max_probes)
            failed_probes = sum(1 for p in report.get("probes", []) if not p.get("ok"))
            evaluated.append({
                "rank_key": (0 if report["passed"] else 1, -float(report["score"]), int(cand["complexity"]), cand["code"]),
                "candidate": {
                    "name": task["name"],
                    "expression": cand["expression"],
                    "code": cand["code"],
                    "complexity": cand["complexity"],
                    "strategy": cand["strategy"],
                },
                "verification": report,
                "passed": bool(report["passed"]),
                "failed_probes": failed_probes,
            })
        evaluated.sort(key=lambda e: e["rank_key"])
        passed = [e for e in evaluated if e["passed"]]
        result["candidates"] = [{
            "expression": e["candidate"]["expression"],
            "complexity": e["candidate"]["complexity"],
            "strategy": e["candidate"]["strategy"],
            "passed": e["passed"],
            "score": e["verification"]["score"],
            "examples_passed": e["verification"]["examples"]["passed"],
            "examples_total": e["verification"]["examples"]["total"],
            "failed_checks": [k for k, v in e["verification"]["checks"].items() if not v["passed"]],
            "failed_properties": [k for k, v in e["verification"]["properties"].items() if not v["passed"]],
        } for e in evaluated]

        if not passed:
            result["status"] = "failed_verification"
            result["selected"] = evaluated[0]
            notes.append("all candidate programs failed at least one verification requirement; nothing was installed")
            result["elapsed_s"] = round(time.perf_counter() - t0, 3)
            return result

        winner = passed[0]
        cand = winner["candidate"]
        report = winner["verification"]
        result["status"] = "success"
        result["selected"] = winner
        if len(passed) > 1:
            notes.append(f"{len(passed)} candidate programs passed; selected the shortest verified program")
        else:
            notes.append("a single verified candidate passed all requirements")
        notes.extend(w for w in report.get("warnings", []) if w not in notes)

        if register:
            compact_verification = {
                "kind": report["verification_kind"],
                "passed": report["passed"],
                "score": report["score"],
                "examples": report["examples"],
                "checks": report["checks"],
                "properties": report["properties"],
                "probes_total": len(report["probes"]),
                "probes_failed": sum(1 for p in report["probes"] if not p["ok"]),
                "static_errors": report["static_errors"],
                "warnings": report["warnings"],
                "critique": report["critique"],
                "elapsed_s": report["elapsed_s"],
            }
            metadata = {
                "description": task["description"] or f"synthesized program for {task['name']}",
                "signature": f"{task['name']}({', '.join(task['args_names'])})",
                "kind": "synthesized_program",
                "source": "first_principles_engine",
                "complexity": cand["complexity"],
                "checks": task["checks"],
                "properties": task["properties"],
                "task": {**public_task(task), "examples": task["examples"], "args_names": task["args_names"]},
                "verification": compact_verification,
            }
            record = self.skills.install(task["name"], cand["code"], metadata)
            result["skill"] = record
            # Consolidate into the causal hypergraph and Hebbian memory.
            skill_label = f"skill:{task['name']}"
            skill_id = self.hg.add_node("skill", skill_label, data={
                "name": task["name"],
                "description": metadata["description"],
                "signature": metadata["signature"],
                "summary": cand["expression"],
                "code": cand["code"],
                "version": record["version"],
                "strategy": cand["strategy"],
                "score": report["score"],
            })
            problem_id = self.hg.ensure_concept(task["name"].replace("_", " "))
            self.hg.add_hyperedge(
                [skill_id], "solves", [problem_id], weight=1.0, confidence=1.0,
                evidence={"source": "first_principles_engine", "sentence": f"Verified program {cand['expression']} solves {task['name']}"},
            )
            for prop in task["properties"]:
                prop_id = self.hg.ensure_concept(f"invariant:{prop}")
                self.hg.add_hyperedge(
                    [skill_id], "satisfies", [prop_id], weight=1.0, confidence=1.0,
                    evidence={"source": "verifier", "sentence": f"{task['name']} satisfies invariant {prop}"},
                )
            try:
                learn_tokens = f"{task['name']} {task['description']} problem solution algorithm program function {cand['expression']} {cand['code']}"
                self.hebbian.observe(learn_tokens, weight=0.5)
            except Exception:
                pass

        result["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return result
