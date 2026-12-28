from __future__ import annotations

import ast
from pathlib import Path

import httpx

from omega_core.runtime.engine import OmegaEngine
from omega_core.swarm.nightly_devourer import NightlyDevourerDaemon
from omega_core.reasoning.project_architect import ProjectArchitect


def test_egyptian_dialect_detection_and_bridge_tmp(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")

    egyptian = [
        "ازاي تعمل كده يا صاحبي؟ الموضوع ده سهل اوي.",
        "انا عايز اروح المشوار دلوقتي ومش عارف الطريق.",
        "هو ده الصح ولا ايه؟ بص كده هتفهم.",
    ]
    formal = [
        "كيف يمكنك القيام بذلك يا صديقي؟ هذا الموضوع سهل للغاية.",
        "أريد الذهاب إلى المشوار الآن ولا أعرف الطريق.",
        "هل هذا صحيح أم لا؟ انظر هكذا ستفهم.",
    ]
    for t in egyptian:
        engine.observe_style(t, "egyptian", lang="arz")
    for t in formal:
        engine.observe_style(t, "formal", lang="ar")

    det = engine.detect_style("ازاي اذاكر بسرعة؟ أنا مش فاهم", lang="arz")
    scores = {s["style"]: s["score"] for s in det.get("scores", [])}
    assert scores.get("egyptian", 0) >= scores.get("formal", 0)

    # bridge dialect tokens to MSA using learned vectors/context + shared roots
    engine.learn_text("الولد راح المدرسة ومش عايز يذاكر الطريق", title="eg", source="test", lang_hint="arz", topic="study")
    engine.learn_text("الولد ذهب إلى المدرسة ولا يريد أن يذاكر الطريق", title="msa", source="test", lang_hint="ar", topic="study")
    assert "arz" in engine.language.languages
    assert "ar" in engine.language.languages
    bridge = engine.bridge_dialects("arz", "ar", min_similarity=0.0, max_pairs=20)
    assert bridge["ok"] is True
    assert bridge["links"] >= 1


def test_write_article_multi_paragraph(tmp_path: Path):
    engine = OmegaEngine(tmp_path / "home")
    engine.learn_text("الماء ضروري للحياة. الماء يدعم الصحة. نقص الماء يسبب الجفاف. الجفاف يضر الجسم.", title="water", source="test", lang_hint="ar")
    engine.learn_text("الرياضة تحسن الصحة. الرياضة تقلل التوتر. التوتر يضر النوم.", title="sport", source="test", lang_hint="ar")
    engine.hg.add_claim("الماء", "يدعم", "الصحة", confidence=0.9, evidence={"sentence": "الماء يدعم الصحة", "doc_id": "d1", "source": "test"})
    engine.hg.add_claim("نقص الماء", "يسبب", "الجفاف", confidence=0.9, evidence={"sentence": "نقص الماء يسبب الجفاف", "doc_id": "d1", "source": "test"})
    engine.hg.add_claim("الرياضة", "تحسن", "الصحة", confidence=0.9, evidence={"sentence": "الرياضة تحسن الصحة", "doc_id": "d2", "source": "test"})

    art = engine.write_article("الماء", lang="ar", style="formal", max_paragraphs=4)
    assert art["ok"] is True
    assert len(art["paragraphs"]) >= 3
    assert "\n\n" in art["text"]
    assert "الماء" in art["text"]

    art2 = engine.write_article("الماء", lang="ar", style="egyptian", max_paragraphs=4)
    assert art2["ok"] is True
    assert len(art2["paragraphs"]) >= 3
    assert "الموضوع ده" in art2["text"] or "في الآخر" in art2["text"]


def test_nightly_devourer_mock_transport_checkpoint_and_storage_guard(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        params = dict(request.url.params)
        if "/api/rest_v1/page/summary/" in url:
            title = url.rsplit("/", 1)[-1].replace("_", " ")
            return httpx.Response(200, json={"title": title, "extract": f"{title} is important. {title} helps people learn.", "content_urls": {"desktop": {"page": url}}, "lang": "en"})
        if "/w/api.php" in url:
            if params.get("prop") == "extracts|info" or params.get("prop") == "extracts":
                title = params.get("titles", "Topic")
                return httpx.Response(200, json={"query": {"pages": {"1": {"pageid": 1, "title": title, "extract": f"{title} is important. {title} improves understanding.", "fullurl": f"https://example.test/wiki/{title}"}}}})
            if params.get("list") == "search":
                return httpx.Response(200, json={"query": {"search": [{"title": params.get("srsearch", "Topic")}]}})
            if params.get("prop") == "langlinks":
                return httpx.Response(200, json={"query": {"pages": {"1": {"langlinks": [{"lang": "ar", "*": "موضوع"}, {"lang": "zh", "*": "主题"}]}}}})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    engine = OmegaEngine(tmp_path / "home")
    engine.limit_bytes = 1024 * 1024  # 1MB tiny test limit to force guard
    daemon = NightlyDevourerDaemon(engine, hours=0.0005, checkpoint_mins=0.0001, checkpoint_docs=1,
                                   max_home_fraction=0.0, transport=transport, wiki_base_url="https://example.test",
                                   sleep_fn=lambda s: None, max_runs=3, train_steps_per_checkpoint=0)
    report = daemon.run()
    assert report["ok"] is True
    assert report["runs"] >= 1
    assert report["checkpoint_count"] >= 2
    assert any("guard" in cp for cp in report["checkpoints"])
    assert (tmp_path / "home" / "hypergraph.omhg").exists()


def test_nightly_devourer_surfaces_http_errors(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": "blocked"}, text="Forbidden")

    transport = httpx.MockTransport(handler)
    engine = OmegaEngine(tmp_path / "home")
    seen = []
    daemon = NightlyDevourerDaemon(engine, hours=0.0005, checkpoint_mins=1.0, checkpoint_docs=10,
                                   max_home_fraction=0.9, transport=transport, wiki_base_url="https://example.test",
                                   sleep_fn=lambda s: None, max_runs=2, train_steps_per_checkpoint=0)
    report = daemon.run(on_progress=lambda info: seen.append(info))
    assert report["ok"] is True
    assert report["runs"] == 2
    # errors must be recorded, not silently swallowed
    assert len(report["errors"]) >= 1
    assert any("403" in str(e.get("error", "")) for e in report["errors"])
    # progress must expose last_error
    assert any(p.get("last_error") for p in seen)


def test_nightly_devourer_multilang_en_ar_zh_no_typeerror(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        params = dict(request.url.params)
        lang = "ar" if "ar.wikipedia" in url else ("zh" if "zh.wikipedia" in url else "en")
        if "/api/rest_v1/page/summary/" in url:
            title = url.rsplit("/", 1)[-1].replace("_", " ")
            if lang == "ar":
                text = "????? ????????? ??? ???. ????? ??? ???? ???????."
            elif lang == "zh":
                text = "??????????????????"
            else:
                text = f"{title} is important. It helps people learn."
            return httpx.Response(200, json={"title": title, "extract": text, "content_urls": {"desktop": {"page": url}}, "lang": lang})
        if "/w/api.php" in url:
            if params.get("list") == "search":
                t = params.get("srsearch", "Topic")
                return httpx.Response(200, json={"query": {"search": [{"title": t, "snippet": t}]}})
            if params.get("prop") == "langlinks":
                return httpx.Response(200, json={"query": {"pages": {"1": {"langlinks": [{"lang": "en", "*": "Topic"}, {"lang": "ar", "*": "?????"}]}}}})
            title = params.get("titles") or params.get("gsrsearch") or params.get("srsearch") or "Topic"
            if lang == "ar":
                text = "????? ????????? ??? ???. ????? ??? ???? ???????."
            elif lang == "zh":
                text = "??????????????????"
            else:
                text = f"{title} is important. It improves understanding."
            # handles both normal extract and generator=search bulk
            return httpx.Response(200, json={"query": {"pages": {"1": {"pageid": 1, "title": title, "extract": text, "fullurl": f"https://{lang}.wikipedia.org/wiki/{title}", "langlinks": [{"lang": "en", "*": "Topic"}]}}}})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    engine = OmegaEngine(tmp_path / "home")
    curriculum = [
        {"topic": "software engineering", "lang": "en", "domain": "software"},
        {"topic": "????? ?????????", "lang": "ar", "domain": "software"},
        {"topic": "???? ????? ???????", "lang": "ar", "domain": "egyptian"},
        {"topic": "????", "lang": "zh", "domain": "software"},
    ]
    seen = []
    daemon = NightlyDevourerDaemon(engine, hours=0.01, checkpoint_mins=60, checkpoint_docs=10,
                                   max_home_fraction=0.9, curriculum=curriculum, transport=transport,
                                   wiki_base_url="https://{lang}.wikipedia.org",
                                   sleep_fn=lambda s: None, max_runs=4, train_steps_per_checkpoint=0)
    report = daemon.run(on_progress=lambda info: seen.append(info))
    assert report["ok"] is True
    assert report["runs"] == 4
    assert report["learned_docs"] >= 4
    assert not any("TypeError" in str(e.get("error", "")) for e in report["errors"])
    assert not any("not 'list'" in str(e.get("error", "")) for e in report["errors"])
    langs = {p.get("lang") for p in seen}
    assert {"en", "ar", "zh"}.issubset(langs)


def test_nightly_devourer_swarm_fallback_handles_list_fetched(tmp_path: Path, monkeypatch):
    # Regression: SwarmDevourer returns fetched as a list; fallback must not crash with TypeError.
    engine = OmegaEngine(tmp_path / "home")
    daemon = NightlyDevourerDaemon(engine, hours=0.01, checkpoint_mins=60, checkpoint_docs=10,
                                   transport=None, wiki_base_url="https://example.invalid",
                                   sleep_fn=lambda s: None, max_runs=1, train_steps_per_checkpoint=0)

    class FakeSwarm:
        def __init__(self, **kw):
            pass
        def crawl_sync(self, seeds, on_document=None, query=None, **kw):
            if on_document:
                on_document({"title": "t", "text": "hello world " * 20, "source": "web", "url": "https://x.test", "final_url": "https://x.test", "lang": "en"})
            return {"ok": True, "fetched": [{"url": "https://x.test"}], "pages_fetched": 1, "errors": []}

    import omega_core.swarm.nightly_devourer as nd
    monkeypatch.setattr(nd, "SwarmDevourer", FakeSwarm)
    monkeypatch.setattr(nd.UniversalDevourer, "devour_wikipedia", lambda *a, **k: {"fetched": 0, "errors": [], "documents": [], "langlinks": []})
    # avoid real arXiv network in this regression test
    monkeypatch.setattr(daemon, "_fallback_arxiv", lambda *a, **k: {"ok": False, "fetched": 0, "skipped": "test"})

    report = daemon.run()
    assert report["runs"] == 1
    assert report["learned_docs"] >= 1
    assert not any("not 'list'" in str(e.get("error", "")) for e in report["errors"])


def test_build_webapp_and_api_projects_and_ast_scan(tmp_path: Path):
    arch = ProjectArchitect()
    web = arch.build("webapp", out_dir=tmp_path / "webapp", name="My WebApp", spec={})
    api = arch.build("api", out_dir=tmp_path / "api", name="My API", spec={})
    for rep, root in [(web, tmp_path / "webapp"), (api, tmp_path / "api")]:
        assert rep["ok"] is True
        assert rep["file_count"] >= 5
        scan = rep["scan"]
        assert scan["summary"]["high"] == 0
        for p in root.rglob("*.py"):
            ast.parse(p.read_text(encoding="utf-8"))
    import sys
    sys.path.insert(0, str(tmp_path / "api"))
    try:
        for mod in list(sys.modules):
            if mod == "backend" or mod.startswith("backend."):
                del sys.modules[mod]
        from backend.main import create_app  # type: ignore
        from fastapi.testclient import TestClient
        client = TestClient(create_app(db_path=tmp_path / "api" / "app.db"))
        assert client.get("/api/health").status_code == 200
    finally:
        sys.path = [p for p in sys.path if p != str(tmp_path / "api")]
        for mod in list(sys.modules):
            if mod == "backend" or mod.startswith("backend."):
                del sys.modules[mod]


def test_nightly_no_repeat_topics_and_dynamic_expansion(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        params = dict(request.url.params)
        if "/api/rest_v1/page/summary/" in url:
            title = url.rsplit("/", 1)[-1].replace("_", " ")
            return httpx.Response(200, json={"title": title, "extract": f"{title} is important. {title} helps people learn.", "content_urls": {"desktop": {"page": url}}, "lang": "en"})
        if "/w/api.php" in url:
            title = params.get("titles") or params.get("gsrsearch") or params.get("srsearch") or "Topic"
            if params.get("list") == "search":
                return httpx.Response(200, json={"query": {"search": [{"title": title}]}})
            if params.get("prop") == "langlinks":
                return httpx.Response(200, json={"query": {"pages": {"1": {"langlinks": [{"lang": "ar", "*": "?????"}]}}}})
            return httpx.Response(200, json={"query": {"pages": {"1": {"pageid": 1, "title": title, "extract": f"{title} is important. {title} improves understanding.", "fullurl": f"https://example.test/wiki/{title}", "langlinks": [{"lang":"ar","*":"?????"}]}}}})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    engine = OmegaEngine(tmp_path / "home")
    curriculum = [
        {"topic": "software engineering", "lang": "en", "domain": "software"},
        {"topic": "software engineering", "lang": "en", "domain": "software"},  # duplicate
        {"topic": "algorithm", "lang": "en", "domain": "algorithms"},
    ]
    seen = []
    daemon = NightlyDevourerDaemon(engine, hours=0.01, checkpoint_mins=60, checkpoint_docs=10,
                                   max_home_fraction=0.9, curriculum=curriculum, transport=transport,
                                   wiki_base_url="https://example.test",
                                   sleep_fn=lambda s: None, max_runs=3, train_steps_per_checkpoint=0)
    report = daemon.run(on_progress=lambda info: seen.append(info))
    topics = [p.get("topic") for p in seen]
    # duplicate should be skipped; expansion should fill in
    assert topics[0] == "software engineering"
    assert topics[1] == "algorithm"
    assert len(topics) == 3
    assert len(set((t or '').lower() for t in topics)) == 3
    assert report["runs"] == 3


def test_nightly_evolution_every_5_minutes_and_hook(tmp_path: Path, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        params = dict(request.url.params)
        title = params.get("titles") or params.get("gsrsearch") or params.get("srsearch") or "Topic"
        if "/w/api.php" in url:
            if params.get("list") == "search":
                return httpx.Response(200, json={"query": {"search": [{"title": title}]}})
            return httpx.Response(200, json={"query": {"pages": {"1": {"pageid": 1, "title": title, "extract": f"{title} is important. {title} improves understanding.", "fullurl": f"https://example.test/wiki/{title}", "langlinks": []}}}})
        if "/api/rest_v1/page/summary/" in url:
            title = url.rsplit("/", 1)[-1].replace("_", " ")
            return httpx.Response(200, json={"title": title, "extract": f"{title} is important.", "content_urls": {"desktop": {"page": url}}, "lang": "en"})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    engine = OmegaEngine(tmp_path / "home")
    # defaults must be 5 minutes
    d0 = NightlyDevourerDaemon(engine, transport=transport)
    assert d0.checkpoint_mins == 5.0
    assert d0.evolve_every_mins == 5.0

    daemon = NightlyDevourerDaemon(engine, hours=1.0, checkpoint_mins=60, checkpoint_docs=10,
                                   max_home_fraction=0.9, curriculum=[{"topic": "physics", "lang": "en", "domain": "physics"}],
                                   transport=transport, wiki_base_url="https://example.test",
                                   sleep_fn=lambda s: None, max_runs=1, train_steps_per_checkpoint=0,
                                   evolve_every_mins=0.001)
    # force evolution hook to run (enabled despite mock transport)
    daemon.enable_evolution = True
    called = {}
    def fake_evolve_once(**kwargs):
        called["yes"] = True
        called["kwargs"] = kwargs
        return {"ok": True, "skills": {"count": 0}}
    monkeypatch.setattr(engine, "evolve_once", fake_evolve_once)

    import omega_core.swarm.nightly_devourer as nd
    t = {"v": 1000.0}
    def fake_monotonic():
        t["v"] += 1.0  # small steps so deadline is not exceeded immediately
        return t["v"]
    monkeypatch.setattr(nd.time, "monotonic", fake_monotonic)
    report = daemon.run(max_runs=1)
    assert called.get("yes") is True
    assert any(cp.get("reason") == "evolution" for cp in report.get("checkpoints", []))


def test_night_devour_cli_saves_on_keyboard_interrupt(tmp_path: Path, monkeypatch, capsys):
    import omega as omega_cli
    import omega_core.swarm.nightly_devourer as nd

    class FakeDaemon:
        def __init__(self, *a, **k):
            self.engine = a[0]
        def run(self, **kwargs):
            raise KeyboardInterrupt()

    monkeypatch.setattr(nd, "NightlyDevourerDaemon", FakeDaemon)
    home = tmp_path / "home"
    # create engine state file path by saving once
    engine = OmegaEngine(home)
    engine.learn_text("Hello world. This is a test.", title="t", source="test")
    engine.save()

    args = type("A", (), {"home": str(home), "hours": 0.01, "checkpoint_mins": 5.0, "wiki_base_url": None, "json": False, "max_runs": 1})()
    rc = omega_cli.cmd_night_devour(args)
    out = capsys.readouterr().out
    assert rc == 130
    assert "interrupted" in out.lower()
    assert (Path(home) / "hypergraph.omhg").exists()
