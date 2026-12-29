"""Precision-polish regression tests.

Every test uses ``tmp_path``; the real ``omega_data`` home is never touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from omega_core.learning.hebbian import HebbianMemory
from omega_core.memory.hypergraph import CausalHypergraph
from omega_core.reasoning.deep_thinker import System2Thinker
from omega_core.reasoning.logic import LogicEngine
from omega_core.runtime.engine import OmegaEngine


# --------------------------------------------------------------------------- hypergraph sanitizer
def test_hypergraph_rejects_invalid_triples_and_preserves_documents():
    hg = CausalHypergraph()
    assert hg.add_claim(None, "causes", None) is None
    assert hg.add_claim("", "causes", "heat") is None
    assert hg.add_claim("heat", "", "temperature") is None
    assert hg.add_claim("heat", "causes", "   ") is None
    assert hg.add_claim("heat", "is", "Heat") is None  # relation shorter than 3 chars
    assert hg.add_claim("he", "causes", "temperature") is None  # subject shorter than 3 chars
    assert hg.add_claim("none", "causes", "heat") is None
    assert hg.add_claim("heat", "causes", "heat") is None  # self-claim

    valid = hg.add_claim("heat", "causes", "temperature", confidence=0.9,
                         evidence={"sentence": "Heat causes temperature."})
    assert valid

    # Document nodes (even unusual short/null-like titles) must survive sanitization.
    doc_null = hg.add_document("Null", "First document body.", source="test")
    doc_short = hg.add_document("C", "Second document body.", source="test")

    # Inject legacy junk: invalid short concept node + short-relation claim edge.
    bad_node = hg.add_node("concept", "x")
    heat_node = hg.ensure_concept("heat")
    bad_edge = hg.add_hyperedge([heat_node], "is", [bad_node])

    report = hg.sanitize()
    assert report["removed_nodes"] >= 1
    assert report["removed_edges"] >= 1
    assert bad_node not in hg.nodes
    assert bad_edge not in hg.edges
    assert valid in hg.edges
    assert doc_null in hg.nodes and doc_short in hg.nodes
    stats = hg.stats()
    assert stats["documents"] == 2
    assert stats["claims"] == 1

    # Reloading a snapshot sanitizes as well.
    clone = CausalHypergraph()
    clone.loads(hg.dumps(level=1))
    assert clone.stats()["documents"] == 2
    assert clone.stats()["claims"] == 1


def test_deep_thinker_sanitizes_none_triples_and_causal_paths():
    assert System2Thinker._causal_chain_point(
        {"subject": None, "relation": "causes", "object": None}
    ) == ""
    path_point = System2Thinker._causal_chain_point({
        "path": ["heat", "--causes-->", "temperature"],
        "relation": "causes",
        "confidence": 0.8,
    })
    assert "heat" in path_point and "temperature" in path_point and "None" not in path_point

    hg = CausalHypergraph()
    hg.add_claim("heat", "causes", "temperature", confidence=0.9,
                 evidence={"sentence": "Heat causes temperature."})
    # Legacy garbage that must never reach the output.
    bad_a = hg.add_node("concept", "None")
    bad_b = hg.add_node("concept", "Null")
    hg.add_hyperedge([bad_a], "causes", [bad_b])

    thinker = System2Thinker(hg, LogicEngine())
    result = thinker.think("What causes heat?")
    payload = json.dumps(result, ensure_ascii=False)
    assert "None causes" not in payload
    assert "Null" not in payload
    for path in result["paths"]:
        assert all("None causes None" not in str(p) for p in path["points"])
    assert "Conclusion:" in result["synthesis"]["answer"]


# --------------------------------------------------------------------------- logic cleanup
def test_logic_deduplicates_rules_and_rejects_incomplete_facts():
    logic = LogicEngine()
    # Incomplete / truncated facts are rejected on entry.
    for bad in (
        "and requires the",
        "causes the",
        "the causes of",
        "businesses resulting in increases In",
        "and HHVM supports PHP",
    ):
        assert logic.add_fact(bad) == ""
    assert logic.add_fact("Heat increases temperature") == "Heat increases temperature"
    assert logic.add_fact("rain") == "rain"
    assert len(logic.facts) == 2

    # Same rule with reordered antecedents dedupes and keeps display order + max confidence.
    logic.add_rule(["rain", "cold"], "slippery_road", confidence=0.6)
    logic.add_rule(["cold", "rain"], "slippery_road", confidence=0.9)
    assert len(logic.rules) == 1
    rule = logic.rules[0]
    assert rule["antecedents"] == ["rain", "cold"]
    assert rule["confidence"] == pytest.approx(0.9)

    added = logic.load_rules([
        "rain & cold -> slippery_road",
        "cold & rain -> slippery_road",
        "a -> b",
        "a -> b",
    ], confidence=0.7)
    assert added == 1
    assert len(logic.rules) == 2

    # Simulate a legacy duplicated rule store and clean it.
    logic.rules.append({
        "antecedents": ["cold", "rain"], "consequent": "slippery_road",
        "confidence": 0.95, "source": "legacy",
    })
    removed = logic.clean_rules()
    assert removed == 1
    assert len(logic.rules) == 2
    dup = next(r for r in logic.rules if r["consequent"] == "slippery_road")
    assert dup["confidence"] == pytest.approx(0.95)

    # Simulate a legacy truncated fact and clean it.
    logic.facts["and broken"] = {"prop": "and broken", "confidence": 0.5, "proof": None, "source": "legacy"}
    assert logic.clean_facts() == 1
    assert "and broken" not in logic.facts


def test_engine_cleans_legacy_logic_store_on_load_and_save(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    legacy = {
        "format": "omega-logic-state",
        "version": 1,
        "facts": [
            {"prop": "and requires the", "confidence": 1.0, "source": "legacy"},
            {"prop": "causes the", "confidence": 1.0, "source": "legacy"},
            {"prop": "businesses resulting in increases In", "confidence": 1.0, "source": "legacy"},
            {"prop": "Heat causes temperature", "confidence": 0.9, "source": "legacy"},
            {"prop": "rain", "confidence": 0.8, "source": "legacy"},
        ],
        "rules": [
            {"antecedents": ["rain", "cold"], "consequent": "slippery_road", "confidence": 0.6, "source": "given"},
            {"antecedents": ["cold", "rain"], "consequent": "slippery_road", "confidence": 0.9, "source": "given"},
            {"antecedents": ["rain", "cold"], "consequent": "slippery_road", "confidence": 0.7, "source": "given"},
            {"antecedents": ["slippery_road"], "consequent": "drive_slowly", "confidence": 0.8, "source": "given"},
        ],
    }
    (home / "logic.json").write_text(json.dumps(legacy), encoding="utf-8")

    engine = OmegaEngine(home, hebb_dim=128, hdc_dim=256)
    assert engine.loaded["logic"] is True
    assert sorted(f["prop"] for f in engine.logic.facts.values()) == [
        "Heat causes temperature", "rain",
    ]
    assert len(engine.logic.rules) == 2
    slippery = next(r for r in engine.logic.rules if r["consequent"] == "slippery_road")
    assert slippery["confidence"] == pytest.approx(0.9)

    # Saving rewrites the repaired logic store.
    engine.save()
    saved = json.loads((home / "logic.json").read_text(encoding="utf-8"))
    assert sorted(f["prop"] for f in saved["facts"]) == ["Heat causes temperature", "rain"]
    assert len(saved["rules"]) == 2
    assert engine.logic_add_rule("cold & rain -> slippery_road")["rules"] == 2


# --------------------------------------------------------------------------- discourse guard
def test_discourse_guards_strip_dangling_links_and_dedupe_paragraphs(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home", hebb_dim=128, hdc_dim=256)
    discourse = engine.discourse
    assert discourse._is_dangling_link("Therefore increases.") is True
    assert discourse._is_dangling_link("Therefore supports.") is True
    assert discourse._is_dangling_link("Therefore heat increases temperature.") is False
    assert discourse._strip_dangling_links(
        "Heat causes temperature. Therefore increases.",
        "en",
    ) == "Heat causes temperature."
    assert discourse._strip_dangling_links(
        "Heat causes temperature. Therefore supports.",
        "en",
    ) == "Heat causes temperature."
    deduped = discourse._dedupe_paragraphs([
        "Heat causes temperature in the closed vessel.",
        "Heat causes temperature in the closed vessel!",
        "Pressure causes motion in the piston.",
    ])
    assert len(deduped) == 2

    engine.hg.add_claim("heat", "causes", "temperature", confidence=0.9,
                        evidence={"sentence": "Heat causes temperature."})
    engine.hg.add_claim("heat", "raises", "pressure", confidence=0.9,
                        evidence={"sentence": "Heat raises pressure."})
    engine.hg.add_claim("pressure", "causes", "motion", confidence=0.9,
                        evidence={"sentence": "Pressure causes motion."})

    # Force the composer to emit dangling discourse links.
    engine.language.compose = lambda *a, **k: {"text": "Heat causes temperature. Therefore increases."}
    article = engine.write_article("heat", lang="en", style="formal", max_paragraphs=3)
    assert article["ok"] is True
    assert "Therefore increases." not in article["text"]
    assert "Therefore supports." not in article["text"]
    assert article["paragraphs"]
    for i, a in enumerate(article["paragraphs"]):
        for b in article["paragraphs"][i + 1:]:
            assert discourse._paragraph_similarity(a, b) < 0.8


# --------------------------------------------------------------------------- skill harvester
def test_harvest_skills_installs_verified_skills_and_restores_hebbian_homeostasis(tmp_path: Path):
    home = tmp_path / "home"
    engine = OmegaEngine(home, hebb_dim=128, hdc_dim=256)
    engine.hg.add_node("code_pattern", "python:binary_search:demo", data={
        "language": "python",
        "name": "binary_search",
        "description": "binary search over sorted values",
        "code": "def binary_search(items, target):\n    return -1\n",
    })
    engine.hg.add_document(
        "Algorithms",
        "def quicksort(values):\n    return values\n\n"
        "quicksort, binary search, and dynamic programming are core algorithms.",
        source="test",
    )

    report = engine.harvest_skills(limit=10, timeout=2.0, max_probes=4, save=True)
    assert report["ok"] is True
    assert report["count"] >= 10
    assert len(report["installed"]) >= 10
    assert report["available_count"] >= 10
    assert report["failed"] == []
    assert report["extracted"]["code_patterns"] >= 1
    assert report["extracted"]["documents_scanned"] >= 1
    assert "binary_search" in report["extracted"]["functions"]
    assert "quicksort" in report["extracted"]["functions"]
    assert "binary search" in report["extracted"]["algorithms"]
    assert "dynamic programming" in report["extracted"]["algorithms"]
    assert report["homeostasis"]["ok"] is True
    assert report["homeostasis"]["density_after"] <= report["homeostasis"]["density_before"]
    assert report["saved"]["total_bytes"] > 0
    assert engine.meta["counters"]["harvest_calls"] == 1
    assert engine.meta["counters"]["skills_harvested"] >= 10

    for name in report["installed"]:
        record = engine.skills.get(name)
        assert record is not None
        assert record["verified"] is True
        assert record["source"] == "first_principles_engine"
    run = engine.skills.run("reverse_words", ["hello world"])
    assert run["ok"] is True and run["value"] == "world hello"


def test_harvest_skills_cli_json(tmp_path: Path, capsys):
    import omega

    home = tmp_path / "home"
    rc = omega.main([
        "--home", str(home), "--json", "harvest-skills",
        "--limit", "10", "--max-probes", "4", "--timeout", "2.0", "--no-save",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["count"] >= 10
    assert len(payload["installed"]) >= 10
    assert payload["extracted"]["code_patterns"] == 0
    assert payload["homeostasis"]["ok"] is True
    assert "saved" not in payload


# --------------------------------------------------------------------------- evolution integration
def test_evolve_once_calls_harvester_and_hebbian_homeostasis(tmp_path: Path, monkeypatch):
    import omega_core.runtime.engine as eng_mod

    class FakeDevourer:
        def __init__(self, *a, **k):
            pass

        def devour_wikipedia_bulk(self, *a, **k):
            return {"fetched": 0, "documents": [], "errors": []}

        def devour_arxiv_bulk(self, *a, **k):
            return {"fetched": 0, "documents": [], "errors": []}

    monkeypatch.setattr(eng_mod, "UniversalDevourer", FakeDevourer)

    engine = OmegaEngine(tmp_path / "home", hebb_dim=128, hdc_dim=256)
    engine.learn_text(
        "Physics studies matter and energy. Energy causes motion. "
        "Algorithms use binary search and dynamic programming.",
        title="Physics and algorithms",
        source="test",
    )
    report = engine.evolve_once(topics=["physics"], languages=["en"], urls=[], train_steps=0)
    assert report["ok"] is True
    assert report["skills"]["ok"] is True
    assert report["skills"]["count"] >= 10
    assert len(report["skills"]["synthesized"]) >= 10
    assert report["skills"]["extracted"]["documents_scanned"] >= 1
    assert report["compact"]["ok"] is True
    assert report["compact"]["hebbian_homeostasis"]["ok"] is True
    assert report["self_check"]["ok"] is True
    assert "status" in report
    assert len(engine.skills.list()) >= 10


# --------------------------------------------------------------------------- Hebbian homeostasis
def test_hebbian_homeostasis_normalizes_prunes_and_rescales():
    rng = np.random.default_rng(7)
    w = rng.uniform(0.05, 0.4, (64, 64)).astype(np.float32)
    w = ((w + w.T) * np.float32(0.5)).astype(np.float32)
    np.fill_diagonal(w, rng.uniform(0.05, 0.4, 64).astype(np.float32))

    hb = HebbianMemory(dim=64)
    hb.weights = w.copy()
    hb.weights[0, 1] = hb.weights[1, 0] = 1e-9  # weak noise below pruning floor
    hb.weights[2, 2] = 2.5  # above max_abs -> must be rescaled

    report = hb.homeostasis(target_density=0.1)
    assert report["ok"] is True
    assert report["before_density"] > 0.9
    assert 0.0 < report["after_density"] <= 0.1 + 1e-6
    assert report["after_density"] == pytest.approx(report["density_after"])
    assert report["before_density"] == pytest.approx(report["density_before"])
    assert report["pruned"] > 0
    assert report["pruned"] == report["pruned_weights"] == report["pruned_count"]
    assert report["scale"] < 1.0
    assert report["before_max_abs"] == pytest.approx(2.5, rel=1e-6)
    assert report["after_max_abs"] <= 1.0 + 1e-6
    assert np.allclose(hb.weights, hb.weights.T)
    assert float(np.max(np.abs(hb.weights))) <= 1.0 + 1e-6
    assert hb.weights[0, 1] == 0.0
    assert hb.stats()["nonzero_weights"] == report["after_nonzero"]

    # Zero matrix is a safe no-op.
    empty = HebbianMemory(dim=64)
    empty_report = empty.homeostasis()
    assert empty_report["ok"] is True
    assert empty_report["after_nonzero"] == 0

    # Non-finite weights are scrubbed and prune_quantile maps to a density target.
    hb2 = HebbianMemory(dim=64)
    hb2.weights = w.copy()
    hb2.weights[0, 2] = hb2.weights[2, 0] = np.nan
    report2 = hb2.homeostasis(target_density=1.0, prune_quantile=0.9)
    assert report2["ok"] is True
    assert np.isfinite(hb2.weights).all()
    assert report2["after_density"] <= 0.1 + 1e-6
    assert np.allclose(hb2.weights, hb2.weights.T)
