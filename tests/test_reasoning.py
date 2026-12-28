"""Tests for program synthesis, first-principles invention, symbolic math and logic."""

from __future__ import annotations

import pytest

from omega_core.learning.hebbian import HebbianMemory
from omega_core.memory.hdc import HDC
from omega_core.memory.hypergraph import CausalHypergraph
from omega_core.reasoning.first_principles import FirstPrinciplesEngine
from omega_core.reasoning.logic import LogicEngine
from omega_core.reasoning.math_solver import MathSolver, solve_math
from omega_core.reasoning.sandbox import Sandbox
from omega_core.reasoning.synthesizer import (
    ProgramSynthesizer,
    build_function_code,
    normalize_task,
    public_task,
)
from omega_core.reasoning.verifier import Verifier
from omega_core.skills.registry import SkillRegistry


# --------------------------------------------------------------------------- synthesizer
def test_normalize_task_accepts_shorthand_and_validates():
    task = normalize_task({
        "name": "sum squares",
        "examples": [{"input": [1, 2], "output": 5}, {"input": [], "output": 0}],
    })
    assert task["name"] == "sum_squares"
    assert task["args_names"] == ["x"]
    assert task["checks"] == ["total", "deterministic", "pure"]
    assert task["properties"] == []
    assert task["examples"] == [{"args": [[1, 2]], "expected": 5}, {"args": [[]], "expected": 0}]
    assert task["max_candidates"] == 4

    bad_specs = [
        "not a dict",
        {"name": "f", "examples": []},
        {"name": "f", "examples": [{"args": [1]}]},
        {"name": "f", "examples": [{"args": [1], "expected": 2}, {"args": [1, 2], "expected": 2}]},
        {"name": "f", "args_names": ["s"], "examples": [{"args": [1], "expected": 1}]},
        {"name": "f", "args_names": ["v"], "examples": [{"args": [1], "expected": 1}]},
        {"name": "f", "examples": [{"args": [1], "expected": 1}], "checks": ["magical"]},
        {"name": "f", "examples": [{"args": [1], "expected": 1}], "properties": ["magical"]},
        {"name": "f", "args_names": ["a", "a"], "examples": [{"args": [1, 2], "expected": 1}]},
        {"name": "class", "examples": [{"args": [1], "expected": 1}]},
        {"name": "f", "examples": [{"args": [], "expected": 1}]},
    ]
    for spec in bad_specs:
        with pytest.raises(ValueError):
            normalize_task(spec)  # type: ignore[arg-type]


def test_build_function_code_and_public_task():
    code = build_function_code("hypot2", ["a", "b"], "math.sqrt(a * a + b * b)")
    assert code == "def hypot2(a, b):\n    import math\n    return math.sqrt(a * a + b * b)\n"
    plain = build_function_code("inc", ["x"], "x + 1")
    assert "import" not in plain
    task = normalize_task({
        "name": "inc", "description": "increment", "examples": [{"args": [1], "expected": 2}],
        "checks": ["total"], "properties": ["nonnegative_output"],
    })
    public = public_task(task)
    assert public["name"] == "inc" and public["num_examples"] == 1
    assert "examples" not in public


def test_synthesizer_enumerates_observationally_equivalent_programs():
    synth = ProgramSynthesizer()
    task, candidates = synth.generate({
        "name": "double_all",
        "description": "Double every element of the list.",
        "examples": [
            {"args": [[1, -2, 3]], "expected": [2, -4, 6]},
            {"args": [[]], "expected": []},
            {"args": [[0, 5]], "expected": [0, 10]},
        ],
    })
    assert task["name"] == "double_all"
    assert candidates
    assert all("def double_all(x):" in c["code"] for c in candidates)
    assert any("* 2" in c["expression"] for c in candidates)
    assert [c["complexity"] for c in candidates] == sorted(c["complexity"] for c in candidates)

    _, impossible = synth.generate({
        "name": "impossible",
        "examples": [{"args": [1], "expected": "one"}, {"args": [2], "expected": "two"}],
    })
    assert impossible == []


# --------------------------------------------------------------------------- first principles
def _fpe(tmp_path):
    hdc = HDC(dim=512)
    hg = CausalHypergraph(hdc=hdc)
    hebbian = HebbianMemory(dim=128, active=8, lr=0.5)
    sandbox = Sandbox(default_timeout=5.0)
    skills = SkillRegistry(tmp_path / "skills", sandbox=sandbox)
    return FirstPrinciplesEngine(
        hg, hdc, hebbian, skills, verifier=Verifier(sandbox), synthesizer=ProgramSynthesizer(),
    ), hg, skills


def test_first_principles_invent_registers_runs_and_versions_skill(tmp_path):
    engine, hg, skills = _fpe(tmp_path)
    spec = {
        "name": "add_one_all",
        "description": "Add one to every element of a list of integers.",
        "examples": [
            {"args": [[1, 2, 3]], "expected": [2, 3, 4]},
            {"args": [[]], "expected": []},
            {"args": [[-1, 0, 5]], "expected": [0, 1, 6]},
        ],
        "checks": ["total", "deterministic", "pure"],
    }
    result = engine.invent(spec, register=True, timeout=5.0, max_probes=6)
    assert result["status"] == "success", result["notes"]
    assert result["skill"]["name"] == "add_one_all" and result["skill"]["version"] == 1
    selected = result["selected"]
    assert selected["verification"]["passed"] is True
    assert selected["verification"]["verification_kind"] == "bounded_examples_plus_adversarial_probes"
    assert "bounded verification" in " ".join(selected["verification"]["warnings"])
    assert result["decomposition"]["method"].startswith("observational-equivalence")
    assert result["candidates"] and result["candidates"][0]["passed"] is True

    run = skills.run("add_one_all", [[4, 5]])
    assert run == {"ok": True, "value": [5, 6], "skill": "add_one_all"}
    assert skills.get("add_one_all")["uses"] == 1

    # The invention is consolidated into semantic memory.
    skill_node = hg.find_node("skill:add_one_all", kind="skill")
    assert skill_node is not None
    assert any(e["relation"] == "solves" for e in hg.edges.values() if skill_node["id"] in e["sources"])

    # Inventing the same task again installs a new version.
    again = engine.invent(spec, register=True, timeout=5.0, max_probes=4)
    assert again["status"] == "success"
    assert again["skill"]["version"] == 2
    assert len(skills.list()) == 1


def test_first_principles_rejects_underspecified_spec_without_registering(tmp_path):
    engine, hg, skills = _fpe(tmp_path)
    before = (len(hg.nodes), len(hg.edges))
    with pytest.raises(ValueError):
        engine.invent({"name": "broken", "examples": []})
    assert skills.list() == []
    assert (len(hg.nodes), len(hg.edges)) == before

    result = engine.invent({
        "name": "impossible",
        "examples": [{"args": [1], "expected": "one"}, {"args": [2], "expected": "two"}],
    })
    assert result["status"] == "no_candidate"
    assert result["skill"] is None and skills.list() == []


# --------------------------------------------------------------------------- math
def test_math_solver_algebra_calculus_and_verification():
    solver = MathSolver()
    quad = solver.solve("solve x^2 - 5*x + 6 = 0")
    assert quad["ok"] and quad["operation"] == "solve" and quad["verified"] is True
    assert quad["result"] == "x = 2, 3"
    assert quad["solutions"] == [{"x": "2"}, {"x": "3"}]

    linear = solver.solve("solve 2*x + 3 = 11 for x")
    assert linear["ok"] and linear["result"] == "x = 4" and linear["verified"] is True

    system = solver.solve("solve x + y = 5 and x - y = 1")
    assert system["ok"] and system["verified"] is True
    assert {"x": "3", "y": "2"} in system["solutions"]

    identity = solver.solve("solve x + 1 = x + 1")
    assert identity["ok"] and "identity" in identity["result"]
    contradiction = solver.solve("solve x = x + 1")
    assert contradiction["ok"] and contradiction["result"] == "no solution"

    derivative = solver.solve("diff sin(x) * x^2 for x")
    assert derivative["ok"] and derivative["verified"] is True
    assert derivative["result"] == "x**2*cos(x) + 2*x*sin(x)"
    second = solver.solve("differentiate x^3 order 2")
    assert second["ok"] and second["result"] == "6*x" and second["verified"] is True

    definite = solver.solve("integrate x^2 for x from 0 to 1")
    assert definite["ok"] and definite["result"] == "1/3" and definite["verified"] is True
    assert definite["approx"] == "0.333333333333"
    indefinite = solver.solve("integrate sin(x) for x")
    assert indefinite["ok"] and indefinite["result"] == "-cos(x)" and indefinite["verified"] is True

    assert solver.solve("simplify (x^2 - 1)/(x - 1)")["result"] == "x + 1"
    assert solver.solve("factor x^2 - 1")["result"] == "(x - 1)*(x + 1)"
    assert solver.solve("expand (x + 1)^2")["result"] == "x**2 + 2*x + 1"
    limit = solver.solve("limit sin(x)/x as x -> 0")
    assert limit["ok"] and limit["result"] == "1" and limit["verified"] is True
    determinant = solver.solve("det [[1, 2], [3, 4]]")
    assert determinant["ok"] and determinant["result"] == "-2" and determinant["verified"] is True
    evaluate = solver.solve("2 + 3 * 4")
    assert evaluate["ok"] and evaluate["result"] == "14" and evaluate["operation"] == "evaluate"

    empty = solver.solve("")
    assert empty["ok"] is False and "error" in empty
    assert solve_math("sqrt(16)")["result"] == "4"


# --------------------------------------------------------------------------- logic
def test_logic_forward_chaining_proofs_case_insensitivity_and_confidence():
    logic = LogicEngine()
    assert logic.add_fact("rain") == "rain"
    assert logic.add_fact("cold") == "cold"
    rule1 = logic.parse_rule("rain & cold -> slippery_road")
    assert rule1["antecedents"] == ["rain", "cold"] and rule1["consequent"] == "slippery_road"
    rule2 = logic.parse_rule("if slippery_road then drive_slowly")
    assert rule2["antecedents"] == ["slippery_road"] and rule2["consequent"] == "drive_slowly"
    arabic = logic.parse_rule("إذا كانت الطرق زلقة فإن القيادة بطيئة")
    assert arabic["antecedents"] == ["كانت الطرق زلقة"] and arabic["consequent"] == "القيادة بطيئة"
    with pytest.raises(ValueError):
        logic.parse_rule("this is not a rule")

    result = logic.entails("DRIVE_SLOWLY")
    assert result["proved"] is True and result["confidence"] == 1.0
    assert result["goal"] == "drive_slowly"  # display form comes from the rule consequent
    assert any("rain & cold -> slippery_road" in step for step in result["proof"])
    assert any("slippery_road -> drive_slowly" in step for step in result["proof"])
    assert result["fact_count"] == 4
    missing = logic.entails("sunny")
    assert missing["proved"] is False and missing["confidence"] == 0.0 and missing["proof"] == []

    noisy = LogicEngine()
    noisy.add_fact("a", confidence=0.9, source="sensor")
    noisy.add_rule(["a"], "b", confidence=0.5)
    entailed = noisy.entails("b")
    assert entailed["proved"] is True and entailed["confidence"] == pytest.approx(0.45)
    assert noisy.forward_chain() == 0  # fixpoint reached
    assert noisy.load_rules(["# comment", "", "b -> c"]) == 1
    assert noisy.entails("c")["proved"] is True
