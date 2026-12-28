"""Integration tests for OmegaEngine: persistence, QA, logic, budget, LM, invention, swarm."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omega_core.config import CORE_LIMIT_BYTES
from omega_core.runtime.demo import load_example_tasks
from omega_core.runtime.engine import BudgetExceeded, OmegaEngine

ROOT = Path(__file__).resolve().parent.parent
CORPUS = (ROOT / "examples" / "demo_corpus.txt").read_text(encoding="utf-8")


def test_fresh_engine_status_verify_and_footprint(tmp_path):
    engine = OmegaEngine(tmp_path / "home")
    assert engine.limit_bytes == CORE_LIMIT_BYTES == 1024 ** 3
    status = engine.status()
    assert status["name"] == "OMEGA-SINGULARITY CORE"
    assert status["budget"]["within_budget"] is True
    assert status["hypergraph"]["documents"] == 0
    assert status["skills"]["skills"] == 0
    assert status["bitnet"]["trained"] is False
    assert status["bitnet"]["virtual_binary_weights"] == 524_288
    assert status["bitnet"]["stored_sign_bits"] == 12_288
    assert status["loaded_from_disk"] == {
        "hypergraph": False, "hebbian": False, "bitnet": False, "logic": False, "meta": False,
    }

    report = engine.verify()
    assert report["passed"] is True
    assert len(report["checks"]) == 9
    assert all(check["passed"] for check in report["checks"])
    assert report["counts"]["documents"] == 0

    saved = engine.save()
    assert saved["within_budget"] is True
    assert 0 < saved["total_bytes"] < 200_000
    assert saved["used_fraction"] < 0.001
    assert saved["bitnet_bytes"] > 0 and saved["hebbian_bytes"] > 0 and saved["hypergraph_bytes"] > 0

    reloaded = OmegaEngine(tmp_path / "home")
    assert all(reloaded.loaded.values())
    assert reloaded.status()["budget"]["used_bytes"] == saved["total_bytes"]


def test_learn_ask_bilingual_and_persistence(tmp_path):
    home = tmp_path / "home"
    engine = OmegaEngine(home)
    learned = engine.learn_text(CORPUS, title="Omega Demo Corpus", source="demo")
    assert learned["title"] == "Omega Demo Corpus"
    assert learned["chars"] == len(CORPUS.strip())
    assert learned["language"] == "latin"
    assert learned["claims_extracted"] >= 45
    assert learned["claim_edges"] == learned["claims_extracted"]
    assert learned["hebbian_updates"] >= 1
    assert learned["truncated_in_graph"] is False
    assert learned["scripts"]["latin"] > 500 and learned["scripts"]["arabic"] > 100

    saved = engine.save()
    assert saved["within_budget"] is True and saved["hypergraph_bytes"] > 1000
    assert saved["hebbian_bytes"] > 1000 and saved["hebbian_bytes"] < 1_000_000

    english = engine.ask("What does heat increase?")
    assert english["mode"] == "claim"
    assert english["answer"] == "Heat increases temperature"
    assert english["confidence"] > 0.5
    assert english["claims"][0]["statement"] == "Heat increases temperature"
    assert english["claims"][0]["evidence"][0]["source"] == "demo"
    assert "pressure in a closed gas" in [step["label"] for step in english["causal_chain"]]
    assert english["associations"]
    assert english["sources"] and english["sources"][0]["doc_id"] == learned["doc_id"]
    assert english["answer_scope"] == "grounded_in_stored_documents_and_skills"

    arabic = engine.ask("ماذا يحسن النوم؟")
    assert arabic["mode"] == "claim"
    assert arabic["confidence"] > 0.5
    assert arabic["claims"] and any("النوم" in c["statement"] for c in arabic["claims"])
    assert arabic["causal_chain"]

    unknown = engine.ask("zzzz qqqq xxxx")
    assert unknown["mode"] == "none" and unknown["confidence"] == 0.0
    assert "No grounded answer" in unknown["answer"]
    with pytest.raises(ValueError):
        engine.ask("   ")

    # Reload from disk: memories, associations and graph must survive.
    engine.save()  # persist the three question counters
    reloaded = OmegaEngine(home)
    assert all(reloaded.loaded.values())
    assert reloaded.status()["hypergraph"]["documents"] == 1
    again = reloaded.ask("What does heat increase?")
    assert again["answer"] == english["answer"] and again["mode"] == "claim"
    assert again["associations"], "Hebbian associations must survive int8 persistence"
    assert [a["token"] for a in again["associations"]] == [a["token"] for a in english["associations"]]
    assert reloaded.status()["meta"]["counters"]["learn_calls"] == 1
    assert reloaded.status()["meta"]["counters"]["questions"] == 4  # 3 persisted + the reloaded ask

    # Learning with no explicit title derives one from the first line.
    extra = reloaded.learn_text("Plain start line here.\nWater boils at 100 degrees Celsius.",
                                source="local", learn_hebbian=False, extract_causal_claims=False)
    assert extra["title"] == "Plain start line here."
    assert extra["claims_extracted"] == 0 and extra["hebbian_updates"] == 0
    with pytest.raises(ValueError):
        reloaded.learn_text("   ")


def test_logic_facts_rules_persistence_and_reset(tmp_path):
    home = tmp_path / "home"
    engine = OmegaEngine(home)
    assert engine.logic_add_fact("rain")["facts"] == 1
    assert engine.logic_add_fact("cold")["facts"] == 2
    assert engine.logic_add_rule("rain & cold -> slippery_road")["rules"] == 1
    assert engine.logic_add_rule("if slippery_road then drive_slowly")["rules"] == 2
    result = engine.logic_query("drive_slowly")
    assert result["proved"] is True and result["confidence"] == 1.0
    assert len(result["proof"]) == 4
    assert any("slippery_road -> drive_slowly" in step for step in result["proof"])
    listed = engine.logic_list()
    assert len(listed["facts"]) == 4 and len(listed["rules"]) == 2
    derived = [f for f in listed["facts"] if f["derived"]]
    assert {f["prop"] for f in derived} == {"slippery_road", "drive_slowly"}
    assert engine.logic_query("sunny")["proved"] is False

    # Only asserted facts are persisted; derived facts are recomputed.
    reloaded = OmegaEngine(home)
    listed2 = reloaded.logic_list()
    assert len(listed2["facts"]) == 2  # only asserted facts persist; derived facts are recomputed on query
    assert {f["prop"] for f in listed2["facts"]} == {"rain", "cold"}
    assert len(listed2["rules"]) == 2
    assert reloaded.logic_query("drive_slowly")["proved"] is True

    logic_file = tmp_path / "rules.txt"
    logic_file.write_text(
        "# comment line\nsky_dark\nraining\nsky_dark & raining -> wet_ground\nwet_ground -> roads_slippery\n",
        encoding="utf-8",
    )
    loaded = reloaded.logic_add_file(logic_file)
    assert loaded["facts_added"] == 2 and loaded["rules_added"] == 2
    assert reloaded.logic_query("roads_slippery")["proved"] is True

    reset = reloaded.logic_reset()
    assert reset == {"reset": True}
    assert reloaded.logic_list()["facts"] == [] and reloaded.logic_list()["rules"] == []
    assert not reloaded.logic_path.exists()
    assert OmegaEngine(home).logic_list()["rules"] == []
    with pytest.raises(FileNotFoundError):
        reloaded.logic_add_file(tmp_path / "missing.txt")


def test_budget_is_enforced(tmp_path):
    engine = OmegaEngine(tmp_path / "tiny", limit_bytes=3000)
    with pytest.raises(BudgetExceeded):
        engine.save()
    generous = OmegaEngine(tmp_path / "fine", limit_bytes=2 * 1024 * 1024)
    saved = generous.save()
    assert saved["within_budget"] is True and saved["total_bytes"] < saved["limit_bytes"]


def test_train_lm_generate_save_and_reload(tmp_path):
    home = tmp_path / "home"
    engine = OmegaEngine(home)
    with pytest.raises(ValueError):
        engine.train_lm()  # nothing learned yet and no text/files supplied

    report = engine.train_lm(text=CORPUS, steps=60, batch_size=16, lr=5e-3, eval_every=30, max_bytes=6000)
    assert report["corpus_bytes"] == len(CORPUS.strip().encode("utf-8"))
    assert report["sources"] == ["text"]
    assert len(report["history"]) == 3  # step 0 + two evaluations
    assert report["final"]["val_loss"] < report["baseline"]["val_loss"]
    meta = report["training_meta"]
    assert meta["steps"] == 60 and meta["best_step"] == report["best_step"]
    assert report["model"]["virtual_binary_weights"] == 524_288
    assert engine.status()["bitnet"]["trained"] is True
    assert engine.meta["last_train"]["corpus_bytes"] == len(CORPUS.strip().encode("utf-8"))
    assert engine.meta["counters"]["train_runs"] == 1

    gen_a = engine.generate("Heat increases ", max_new_tokens=24, temperature=0.5, top_k=8, seed=7)
    gen_b = engine.generate("Heat increases ", max_new_tokens=24, temperature=0.5, top_k=8, seed=7)
    assert gen_a["trained"] is True and gen_a["text"] == gen_b["text"]
    assert gen_a["prompt"] == "Heat increases " and len(gen_a["text"]) <= 24
    assert gen_a["max_new_tokens"] == 24 and gen_a["top_k"] == 8

    engine.save()
    reloaded = OmegaEngine(home)
    assert reloaded.status()["bitnet"]["trained"] is True
    assert reloaded.bitnet.training_meta == engine.bitnet.training_meta
    gen_c = reloaded.generate("Heat increases ", max_new_tokens=24, temperature=0.5, top_k=8, seed=7)
    assert gen_c["text"] == gen_a["text"]
    assert reloaded.verify()["passed"] is True

    # Without explicit text/files, training uses learned documents from the hypergraph.
    other = OmegaEngine(tmp_path / "other")
    other.learn_text("Water boils at 100 degrees Celsius. Ice melts at zero degrees Celsius.", title="Boiling")
    rep2 = other.train_lm(steps=5, batch_size=8, eval_every=5)
    assert rep2["sources"] == ["learned_documents"]
    assert rep2["corpus_bytes"] == len(
        other.hg.nodes[next(iter(other.hg.nodes))]["data"]["text"].encode("utf-8")
    )


def test_invent_registers_skill_and_mech_executes_it(tmp_path):
    home = tmp_path / "home"
    engine = OmegaEngine(home)
    task = next(t for t in load_example_tasks() if t["name"] == "sum_even_squares")
    result = engine.invent(task, timeout=5.0, max_probes=8)
    assert result["status"] == "success", result["notes"]
    assert result["saved"]["within_budget"] is True
    assert result["skill"]["name"] == "sum_even_squares"
    assert result["selected"]["verification"]["passed"] is True
    assert result["selected"]["verification"]["verification_kind"] == "bounded_examples_plus_adversarial_probes"

    status = engine.status()
    assert status["skills"]["skills"] == 1 and status["skills"]["names"] == ["sum_even_squares"]
    assert status["meta"]["counters"]["invent_calls"] == 1

    run = engine.run_skill("sum_even_squares", [[2, 4, 6]])
    assert run == {"ok": True, "value": 56, "skill": "sum_even_squares"}
    asked = engine.ask("Compute sum_even_squares([2, 4, 6]) please")
    assert asked["mode"] == "skill_execution"
    assert asked["skill_execution"]["ok"] is True
    assert "56" in asked["answer"] and asked["confidence"] == 0.99
    assert "sum_even_squares" in asked["skills_mentioned"]
    mentioned = engine.ask("Tell me about the sum_even_squares skill")
    assert "sum_even_squares" in mentioned["skills_mentioned"]
    failed = engine.ask("call sum_even_squares('not-a-list')")
    assert failed["mode"] == "skill_execution_failed"
    assert failed["confidence"] == 0.0

    # Reload: the skill stays installed and executable in a fresh sandbox.
    reloaded = OmegaEngine(home)
    assert "sum_even_squares" in reloaded.skills.list()[0]["name"]
    assert reloaded.run_skill("sum_even_squares", [[]]) == {"ok": True, "value": 0, "skill": "sum_even_squares"}
    assert reloaded.verify()["passed"] is True

    # Unmatched specs do not register anything and are not saved.
    counter_before = reloaded.meta["counters"]["invent_calls"]
    impossible = reloaded.invent(
        {"name": "impossible", "examples": [{"args": [1], "expected": "one"}, {"args": [2], "expected": "two"}]},
        save=True,
    )
    assert impossible["status"] == "no_candidate"
    assert reloaded.meta["counters"]["invent_calls"] == counter_before + 1
    assert len(reloaded.skills.list()) == 1


def test_crawl_offline_learns_answers_and_persists(tmp_path, local_site):
    home = tmp_path / "home"
    engine = OmegaEngine(home)
    with pytest.raises(ValueError):
        engine.crawl_sync()

    report = engine.crawl_sync(
        [local_site + "/"], max_pages=3, max_depth=1, time_budget=15.0, self_seed=False,
        allow_private=True, default_delay=0.0,
    )
    assert report["pages_fetched"] == 3
    assert len(report["learned"]) == 3 and report["learn_errors"] == []
    assert report["saved"] and report["saved"]["within_budget"] is True
    assert engine.hg.stats()["documents"] == 3
    assert engine.meta["counters"]["crawl_sessions"] == 1
    assert engine.meta["last_crawl"]["pages_fetched"] == 3

    answer = engine.ask("What does heat increase?")
    assert answer["mode"] == "claim"
    assert answer["answer"] == "Heat increases temperature"
    assert any(src["url"].startswith(local_site) for src in answer["sources"])
    assert any(doc["source"] == "web" for doc in answer["documents"])

    reloaded = OmegaEngine(home)
    assert reloaded.hg.stats()["documents"] == 3
    assert reloaded.ask("What does heat increase?")["answer"] == answer["answer"]

    # arXiv-style query seeding through a fake seeder (no network needed).
    class FakeSeeder:
        async def asearch(self, query, max_results=None, **kwargs):
            return [{"url": local_site + "/research", "title": "Research Notes"}]

    rep2 = engine.crawl_sync(
        query="retrieval augmented generation", seeder=FakeSeeder(), max_pages=2, max_depth=0,
        time_budget=15.0, self_seed=False, follow=False, allow_private=True, default_delay=0.0,
    )
    assert rep2["pages_fetched"] == 1
    assert rep2["seed_queries"][0]["status"] == "ok" and rep2["seed_queries"][0]["results"] == 1
    assert rep2["learned"][0]["title"] == "Research Notes"
    assert rep2["saved"] is not None
    research_doc = engine.hg.nodes[rep2["learned"][0]["doc_id"]]["data"]
    assert research_doc["source"] == "arxiv"
    assert research_doc["crawl"]["discovered_via"] == "arxiv"


def test_bench_small_reports_kernel_and_topology(tmp_path):
    engine = OmegaEngine(tmp_path / "home")
    report = engine.bench(rows=128, cols=256, iterations=2)
    kernel = report["kernel"]
    assert kernel["verified"] is True and kernel["max_abs_diff_vs_numpy"] == 0.0
    assert kernel["rows"] == 128 and kernel["cols"] == 256 and kernel["iterations"] == 2
    assert kernel["effective_gops"] > 0 and kernel["gbytes_per_s"] > 0
    assert report["bitnet"]["virtual_binary_weights"] == 524_288
    assert report["limit_bytes"] == CORE_LIMIT_BYTES
    assert report["footprint_bytes"] >= 0
    assert report["python"] and report["numpy"] and report["cpu_count"] >= 1
    json.dumps(report)  # must be JSON serialisable
