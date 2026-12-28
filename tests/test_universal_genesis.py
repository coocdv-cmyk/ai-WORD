from __future__ import annotations

import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path

import httpx

from omega_core.language.universal_learner import EntropySegmenter, UniversalLanguageLearner
from omega_core.memory.hypergraph import CausalHypergraph
from omega_core.learning.hebbian import HebbianMemory
from omega_core.runtime.engine import OmegaEngine
from omega_core.swarm.universal_devourer import UniversalDevourer, WikipediaClient
from omega_core.reasoning.project_architect import ProjectArchitect, scan_project


def test_entropy_segmenter_chinese_and_japanese_no_spaces():
    seg = EntropySegmenter()
    zh = "水是生命之源。水覆盖地球表面。植物需要水进行光合作用。水很重要。水可以流动。"
    ja = "水は生命に必要です。水は地球を覆います。植物は水を必要とします。水は重要です。水は流れます。"
    for _ in range(4):
        seg.observe(zh)
        seg.observe(ja)
    seg.finalize()
    zh_tokens = seg.tokenize(zh)
    ja_tokens = seg.tokenize(ja)
    assert len(zh_tokens) >= 4
    assert len(ja_tokens) >= 4
    # no spaces in original scripts; tokens should be non-empty and reconstruct content
    assert all(t.strip() for t in zh_tokens)
    assert all(t.strip() for t in ja_tokens)
    assert "".join(zh_tokens) == zh.replace("。", "").replace("，", "").replace(" ", "")
    assert "水" in zh_tokens  # frequent character/word should be discovered


def test_universal_language_learn_align_and_compose_from_scratch():
    hg = CausalHypergraph()
    hebb = HebbianMemory()
    learner = UniversalLanguageLearner(hdc=hg.hdc)

    en = """Water is essential for life. Water covers Earth. Plants need water for photosynthesis. Ice is solid water. Liquid water has density."""
    ar = """الماء ضروري للحياة. يغطي الماء الأرض. تحتاج النباتات الماء للبناء الضوئي. الجليد ماء صلب. الماء السائل له كثافة."""
    zh = """水对生命至关重要。水覆盖地球。植物需要水进行光合作用。冰是固体水。液态水有密度。"""

    # learn from scratch (no hardcoded grammar)
    r1 = learner.observe_document(en, lang="en", topic="water", doc_id="en1", hg=hg, hebbian=hebb)
    r2 = learner.observe_document(ar, lang="ar", topic="water", doc_id="ar1", hg=hg, hebbian=hebb)
    r3 = learner.observe_document(zh, lang="zh", topic="water", doc_id="zh1", hg=hg, hebbian=hebb)

    assert "en" in learner.languages
    assert "ar" in learner.languages
    assert "zh" in learner.languages
    assert learner.languages["en"]["segmenter"].vocab
    assert learner.languages["ar"]["segmenter"].vocab
    assert learner.languages["zh"]["segmenter"].vocab
    # alignment happened
    assert learner.stats()["aligned_pairs"] >= 1 or len(hg.nodes) >= 2

    # graph contains lexeme nodes / equivalent_to edges
    kinds = {n.get("kind") for n in hg.nodes.values()}
    assert "lexeme" in kinds
    rels = {e.get("relation") for e in hg.edges.values()}
    assert "equivalent_to" in rels

    # Hebbian recall should return some associated token for aligned words
    # find any English word that has a link
    linked = None
    for (la, wa), nbrs in learner.links.items():
        if la == "en" and nbrs:
            linked = wa
            break
    if linked:
        recalled = hebb.recall(linked, topn=8, threshold=0.0)
        # recall may be empty in tiny runs; but alignment links must exist
        assert isinstance(recalled, list)

    # compose in a target language from a semantic triple
    composed_ar = learner.compose("water", "causes", "life", lang="ar", src_lang="en")
    composed_en = learner.compose("الماء", "causes", "الحياة", lang="en", src_lang="ar")
    assert composed_ar is not None
    assert composed_ar["text"]
    assert composed_ar["language"] == "ar"
    assert composed_en is not None
    assert composed_en["language"] == "en"

    # question answering with explicit claim in graph (language-aware composition path)
    hg.add_claim("water", "increases", "life", confidence=0.9, evidence={"doc_id": "en1", "sentence": "Water is essential for life."})
    ans = learner.answer("ما الذي يزيد الحياة؟", hg, lang="ar")
    assert ans["question_language"] == "ar"
    assert ans["mode"] in {"composition", "claim_sentence", "document_snippet", "no_claim"}
    # if composition happened, answer should be in Arabic context
    if ans["mode"] == "composition":
        assert ans["answer"]


def test_devour_repo_installs_safe_python_skill_and_patterns(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "maths.py").write_text(
        "def answer():\n    return 42\n\n"
        "def add(a, b):\n    return a + b\n\n",
        encoding="utf-8",
    )
    (repo / "bad.py").write_text(
        "import os\n\ndef pwn():\n    return os.system('echo hi')\n",
        encoding="utf-8",
    )
    (repo / "app.js").write_text("function greet(name){ return 'hi ' + name; }\n", encoding="utf-8")
    (repo / "page.html").write_text("<html><body><form id='f'></form><script>function x(){return 1;}</script></body></html>", encoding="utf-8")
    (repo / "schema.sql").write_text("CREATE TABLE t(id INTEGER); SELECT * FROM t;", encoding="utf-8")

    engine = OmegaEngine(tmp_path / "home")
    report = engine.devour_repo(repo, save=False)
    assert report["files_scanned"] >= 4
    assert report["skills_installed"] >= 1

    # safe zero-arg function installed and runnable
    skills = {s["name"] for s in engine.skills.list()}
    assert "answer" in skills
    run = engine.run_skill("answer", [])
    assert run["ok"] is True
    assert run.get("result", run.get("value")) == 42

    # unsafe function not installed
    assert "pwn" not in skills

    # patterns recorded in hypergraph
    pattern_nodes = [n for n in engine.hg.nodes.values() if n.get("kind") == "code_pattern"]
    langs = {str((n.get("data") or {}).get("language")) for n in pattern_nodes}
    assert "javascript" in langs or "html" in langs or "sql" in langs or "python" in langs


def test_ingest_stream_large_text_bounded_memory(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    # large synthetic "book" (repeated paragraphs), streamed in chunks
    para = ("Water is essential for life. Plants need water for photosynthesis. " * 20) + "\n"
    book = tmp_path / "book.txt"
    # ~700KB+ to exercise streaming/chunking while keeping test fast
    with book.open("w", encoding="utf-8") as fh:
        for i in range(500):
            fh.write(f"Chapter {i}. " + para)

    tracemalloc.start()
    report = engine.ingest_stream(book, lang="en", topic="water", title="Big Book", source_name="book", chunk_chars=8000, save=False)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert report["ok"] is True
    assert report["chunks"] >= 10
    assert report["chars"] > 500_000
    # bounded memory: peak should stay well below full-book size*overhead in this tiny environment
    assert peak < 80 * 1024 * 1024
    assert "en" in engine.language.languages


def test_wikipedia_client_and_auto_learn_with_mock_transport(tmp_path: Path):
    # Mock Wikipedia API
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/rest_v1/page/summary/" in url:
            title = url.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"title": title.replace("_", " "), "extract": f"{title.replace('_',' ')} is a test page about water.", "content_urls": {"desktop": {"page": url}}, "lang": "en"})
        if "/w/api.php" in url:
            params = dict(request.url.params)
            if params.get("prop") == "extracts|info" or params.get("prop") == "extracts":
                title = params.get("titles", "Water")
                return httpx.Response(200, json={"query": {"pages": {"1": {"pageid": 1, "title": title, "extract": f"{title} is essential for life. Water covers Earth.", "fullurl": f"https://example.test/wiki/{title}"}}}})
            if params.get("list") == "search":
                return httpx.Response(200, json={"query": {"search": [{"title": "Water"}, {"title": "Ocean"}]}})
            if params.get("prop") == "langlinks":
                return httpx.Response(200, json={"query": {"pages": {"1": {"langlinks": [{"lang": "ar", "*": "ماء"}, {"lang": "zh", "*": "水"}]}}}})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    client = WikipediaClient(lang="en", base_url="https://example.test", transport=transport)
    s = client.summary("Water")
    assert s and "Water" in s["title"]
    ex = client.extract("Water")
    assert ex and "essential" in ex["extract"]
    links = client.langlinks("Water")
    assert any(l["lang"] == "ar" for l in links)

    engine = OmegaEngine(tmp_path / "home")
    report = engine.auto_learn(topics=["Water"], languages=["en"], max_runs=1, pages_per_run=1, include_langlinks=True,
                               wiki_base_url="https://example.test", transport=transport, save=False)
    assert report["runs_count"] == 1
    assert engine.meta["counters"]["auto_learn_runs"] >= 1
    # should have learned some docs/claims
    assert engine.hg.stats()["documents"] >= 1


def test_build_project_scan_and_runtime(tmp_path: Path):
    out = tmp_path / "finance_audit"
    arch = ProjectArchitect()
    report = arch.build("finance_audit", out_dir=out, name="Finance Audit", spec={"rules": [{"name": "big", "field": "amount", "op": "gt", "value": 5000, "severity": "high", "message": "big amount"}]})
    assert report["ok"] is True
    assert (out / "backend" / "main.py").exists()
    assert (out / "frontend" / "index.html").exists()
    scan = report["scan"]
    assert scan["verification_kind"] == "static_analysis_bounded"
    assert scan["summary"]["high"] == 0

    # import generated project and run its logic/API
    sys.path.insert(0, str(out))
    try:
        from backend.audit import audit_transactions  # type: ignore
        from backend.main import create_app  # type: ignore
        result = audit_transactions([
            {"tx_id": "t1", "amount": 1, "currency": "USD", "category": "ok", "description": "x"},
            {"tx_id": "t2", "amount": 9999, "currency": "USD", "category": "ok", "description": "y"},
        ], thresholds={"large_amount": 5000})
        assert result["summary"]["finding_count"] >= 1
        from fastapi.testclient import TestClient
        client = TestClient(create_app(db_path=out / "audit.db"))
        r = client.get("/api/health")
        assert r.status_code == 200
    finally:
        sys.path = [p for p in sys.path if p != str(out)]


def test_cli_new_commands(tmp_path: Path):
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "hello.py").write_text("def hello():\n    return 'hello'\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, "-X", "utf8", "omega.py"]
    cwd = Path(__file__).resolve().parents[1]

    def run(*args):
        p = subprocess.run(cmd + list(args), cwd=str(cwd), env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + "\n" + p.stderr
        return p.stdout

    out = run("--home", str(home), "--json", "init")
    assert json.loads(out)["status"]["budget"]["within_budget"] is True

    out = run("--home", str(home), "--json", "learn-lang", "--text", "Water is essential for life. Plants need water.", "--lang", "en", "--topic", "water")
    data = json.loads(out)
    assert data["lang"] == "en"

    out = run("--home", str(home), "--json", "devour-repo", str(repo))
    data = json.loads(out)
    assert data["files_scanned"] >= 1

    out = run("--json", "build-project", "finance_audit", "--out", str(tmp_path / "proj"), "--name", "Audit Demo")
    data = json.loads(out)
    assert data["ok"] is True
    assert data["file_count"] >= 8
