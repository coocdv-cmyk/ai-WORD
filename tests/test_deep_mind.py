from __future__ import annotations

import json
from pathlib import Path

from omega_core.runtime.engine import OmegaEngine
from omega_core.reasoning.deep_thinker import System2Thinker
from omega_core.reasoning.logic import LogicEngine
from omega_core.memory.hypergraph import CausalHypergraph


def test_deep_thinker_decomposes_and_builds_3_paths(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    engine.learn_text("Smoking causes cancer. Exercise improves health. Sleep improves memory.", title="health", source="test")
    result = engine.deep_ask("How does smoking affect health?")
    assert result["ok"] is True
    assert len(result["subquestions"]) == 4
    assert len(result["paths"]) == 3
    names = {p["name"] for p in result["paths"]}
    assert names == {"empirical", "causal", "formal"}
    assert result["critique"]["ok"] is True
    assert "answer" in result["synthesis"]
    assert "Conclusion:" in result["synthesis"]["answer"]
    # each path has confidence and points
    for p in result["paths"]:
        assert 0.0 <= float(p["confidence"]) <= 1.0
        assert isinstance(p["points"], list)


def test_deep_thinker_critic_detects_contradiction():
    hg = CausalHypergraph()
    logic = LogicEngine()
    thinker = System2Thinker(hg, logic)
    paths = [
        {"name": "empirical", "confidence": 0.8, "points": ["smoking causes cancer"], "conclusion": "x"},
        {"name": "causal", "confidence": 0.2, "points": ["smoking prevents cancer"], "conclusion": "y"},
        {"name": "formal", "confidence": 0.5, "points": ["no proof"], "conclusion": "z"},
    ]
    critique = thinker._critic(paths)
    assert critique["contradiction_count"] >= 1
    assert any(c["type"] == "relation_conflict" for c in critique["contradictions"])


def test_custom_project_from_prompt_passes_scan(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    out = tmp_path / "todoapp"
    report = engine.build_project("custom", out_dir=out, name="Todo Manager",
                                  prompt="Build a todo app for projects and tasks with status and priority")
    assert report["ok"] is True
    assert report["project_type"] == "custom"
    scan = report["scan"]
    assert scan["ok"] is True
    assert scan["summary"]["high"] == 0
    # endpoints reflect extracted entities
    eps = " ".join(report.get("endpoints", []))
    assert "/api/health" in eps
    assert "/api/projects" in eps
    assert "/api/tasks" in eps
    # generated python is AST-valid (scan already checked, but assert files exist)
    assert (out / "backend" / "app.py").exists()
    assert (out / "backend" / "models.py").exists()
    assert (out / "frontend" / "index.html").exists()
    # blueprint merge safe (no blueprint)
    assert report["blueprints_merged"] == 0


def test_custom_project_uses_latest_blueprint(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    # inject a blueprint node
    engine.hg.add_node("design_blueprint", "site:example", data={"colors": ["#ff0000"], "fonts": ["Inter"]})
    out = tmp_path / "shop"
    report = engine.build_project("custom", out_dir=out, name="Shop",
                                  prompt="E-commerce store for products and orders")
    assert report["ok"] is True
    assert report["blueprints_merged"] >= 1
    css = (out / "frontend" / "styles.css").read_text(encoding="utf-8")
    assert "#ff0000" in css or "Blueprint tokens" in css


def test_inductive_rule_miner_extracts_horn_rules():
    hg = CausalHypergraph()
    logic = LogicEngine()
    # repeated causal chain: A causes B, B causes C ; D causes B, B causes E
    hg.add_claim("rain", "causes", "wet ground", confidence=0.9)
    hg.add_claim("wet ground", "causes", "slippery road", confidence=0.9)
    hg.add_claim("sprinkler", "causes", "wet ground", confidence=0.8)
    hg.add_claim("wet ground", "causes", "mud", confidence=0.8)
    result = logic.mine_from_hypergraph(hg, min_support=2, max_rules=20)
    assert result["ok"] is True
    assert result["mined_rules"] >= 1
    assert result["total_rules"] >= 1
    # mined rules are horn-like (have antecedents and consequent)
    rule = result["rules"][0]
    assert isinstance(rule["antecedents"], list)
    assert len(rule["antecedents"]) >= 2
    assert isinstance(rule["consequent"], str)


def test_article_language_purity_english(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    # learn mixed content
    engine.learn_text("Physics is the study of matter. Energy causes motion. الفيزياء علم مهم. Physik ist wichtig.", title="Physics", source="test")
    art = engine.write_article("Physics and energy", lang="en", style="formal", max_paragraphs=3)
    assert art["ok"] is True
    text = art["text"]
    # no Arabic script in English article
    import re
    assert not re.search(r"[\u0600-\u06FF]", text), text
    # conclusion in English
    assert "linked to multiple learned factors" in text.lower() or "this topic" in text.lower()
    # paragraphs exist
    assert len(art["paragraphs"]) >= 1


def test_article_language_purity_arabic(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    engine.learn_text("الذكاء الاصطناعي يغير العالم. التعلم الآلي يساعد الحاسوب. AI is changing the world.", title="AI", source="test")
    art = engine.write_article("الذكاء الاصطناعي", lang="ar", style="formal", max_paragraphs=3)
    assert art["ok"] is True
    text = art["text"]
    # conclusion should be Arabic (contains Arabic script)
    import re
    assert re.search(r"[\u0600-\u06FF]", text)
    # should not contain long Latin injected words
    latin_runs = re.findall(r"[A-Za-z]{3,}", text)
    assert len(latin_runs) == 0, latin_runs

def test_deep_ask_gathers_evidence_per_subquestion(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    engine.learn_text("Rain causes floods. Floods damage roads. Roads enable transport.", title="infra", source="test")
    res = engine.deep_ask("How does rain affect transport?")
    assert res["ok"] is True
    # 4 subquestions + 1 main-question evidence pass
    assert len(res["evidence"]) == 5
    assert all("query" in ev for ev in res["evidence"])
    # merged evidence fed paths (at least some claims/causal/concepts across paths)
    total_points = sum(len(p.get("points", [])) for p in res["paths"])
    assert total_points >= 3


def test_write_article_auto_detects_language(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    engine.learn_text("Physics studies matter and energy. Energy causes motion.", title="Physics", source="test")
    # no lang passed => should auto-detect English topic
    art = engine.write_article("Physics and energy", style="formal", max_paragraphs=3)
    assert art["ok"] is True
    assert art["language"] == "en"
    import re
    assert not re.search(r"[؀-ۿ]", art["text"])

    # Arabic topic auto-detected
    art_ar = engine.write_article("\u0627\u0644\u0630\u0643\u0627\u0621 \u0627\u0644\u0627\u0635\u0637\u0646\u0627\u0639\u064a", style="formal", max_paragraphs=2)
    assert art_ar["language"] == "ar"
    assert re.search(r"[؀-ۿ]", art_ar["text"])
