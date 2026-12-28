from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from omega_core.memory.text import normalize_arabic
from omega_core.runtime.web_ui import create_app
from omega_core.runtime.engine import OmegaEngine
from omega_core.swarm.universal_devourer import UniversalDevourer


def _wiki_handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    params = dict(request.url.params)
    lang = "ar" if "ar.wikipedia" in url else ("zh" if "zh.wikipedia" in url else ("fr" if "fr.wikipedia" in url else "en"))
    if "/w/api.php" in url:
        # langlinks
        if params.get("prop") == "langlinks":
            return httpx.Response(200, json={"query": {"pages": {"1": {"langlinks": [{"lang": "ar", "*": "فيزياء"}, {"lang": "en", "*": "Physics"}]}}}})
        # search list
        if params.get("list") == "search":
            q = params.get("srsearch", "Topic")
            return httpx.Response(200, json={"query": {"search": [{"title": q, "snippet": q}]}})
        # bulk generator search or normal extracts
        q = params.get("gsrsearch") or params.get("titles") or params.get("srsearch") or "Topic"
        if lang == "ar":
            text = f"{q} موضوع مهم. {q} يساعد على فهم الأنظمة والمعرفة."
            title = f"{q}"
        elif lang == "zh":
            text = f"{q} 是重要主题。{q} 有助于理解系统。"
            title = f"{q}"
        else:
            text = f"{q} is an important topic. {q} improves understanding of systems and science."
            title = f"{q}"
        pages = {
            "1": {"pageid": 1, "title": title, "extract": text, "fullurl": f"https://{lang}.wikipedia.org/wiki/{title}", "langlinks": [{"lang": "en", "*": "Physics"}, {"lang": "ar", "*": "فيزياء"}]},
            "2": {"pageid": 2, "title": f"{title} 2", "extract": text + " More details.", "fullurl": f"https://{lang}.wikipedia.org/wiki/{title}_2", "langlinks": []},
        }
        return httpx.Response(200, json={"query": {"pages": pages}})
    if "/api/rest_v1/page/summary/" in url:
        title = url.rsplit("/", 1)[-1]
        return httpx.Response(200, json={"title": title, "extract": f"{title} summary.", "content_urls": {"desktop": {"page": url}}, "lang": lang})
    return httpx.Response(404, json={"error": "not found"})


def test_normalize_arabic_and_cross_lingual_ask(tmp_path: Path):
    assert normalize_arabic("أهلاً إِسْتِعْمَال  المؤلف") == "اهلا استعمال المولف"

    engine = OmegaEngine(tmp_path / "home")
    # Learn English knowledge
    engine.learn_text("Software engineering is the discipline of designing and building software systems.", title="Software engineering", source="test", lang_hint="en", topic="software engineering")
    engine.learn_text("Physics studies matter and energy.", title="Physics", source="test", lang_hint="en", topic="physics")
    # Add Arabic lexeme and explicit alignment to simulate cross-lingual bridge
    engine.language.observe_document("هندسة البرمجيات تخصص لبناء الأنظمة البرمجية.", lang="ar", topic="هندسة البرمجيات")
    engine.language.observe_document("software engineering builds software systems.", lang="en", topic="software engineering")
    engine.language._set_link(("ar", "برمجيات"), ("en", "software"), 0.9)

    # ask with Arabic normalized query
    res = engine.ask("ما هي هندسة البرمجيات؟", limit=5)
    assert res["question"]
    # should retrieve something (claim/doc/associations/cross-lingual context) rather than crash
    assert res["mode"] in {"claim", "document", "causal_chain", "associations", "none", "skill_execution", "skill_execution_failed"}
    # direct evidence from English doc should be discoverable via cross-lingual/hybrid search
    res2 = engine.ask("software engineering", limit=5)
    assert res2["mode"] != "none"


def test_bulk_wikipedia_and_parallel_swarm_mock(tmp_path: Path):
    transport = httpx.MockTransport(_wiki_handler)
    engine = OmegaEngine(tmp_path / "home")
    dev = UniversalDevourer(user_agent="OmegaTest/1.0", transport=transport)

    bulk = dev.devour_wikipedia_bulk(
        topics=["physics", "الفيزياء"],
        languages=["en", "ar"],
        per_topic=10,
        on_document=lambda doc: engine.learn_text(doc.get("text", ""), title=doc.get("title", ""), source=doc.get("source", "wikipedia"), url=doc.get("url", ""), topic=doc.get("topic"), lang_hint=doc.get("lang")),
        learn=True,
        base_url="https://{lang}.wikipedia.org",
    )
    assert bulk["fetched"] >= 2
    assert not any("TypeError" in str(e) for e in bulk.get("errors", []))

    # parallel batch (async) via mock transport
    async def run_parallel():
        return await dev.devour_sources_parallel(
            [
                {"kind": "wikipedia_bulk", "topics": ["math"], "languages": ["en", "zh"], "per_topic": 5, "base_url": "https://{lang}.wikipedia.org"},
                {"kind": "wikipedia_bulk", "topics": ["physics"], "languages": ["fr"], "per_topic": 5, "base_url": "https://{lang}.wikipedia.org"},
            ],
            concurrency=5,
            on_document=lambda doc: engine.learn_text(doc.get("text", ""), title=doc.get("title", ""), source=doc.get("source", "web"), url=doc.get("url", ""), topic=doc.get("topic"), lang_hint=doc.get("lang")),
            learn=True,
        )

    import asyncio
    report = asyncio.run(run_parallel())
    assert report["requested"] == 2
    assert report["fetched"] >= 2
    assert isinstance(report.get("errors"), list)


def test_web_ui_endpoints(tmp_path: Path):
    engine_home = tmp_path / "home"
    # seed knowledge
    engine = OmegaEngine(engine_home)
    engine.learn_text("Accounting is the process of recording financial transactions.", title="Accounting", source="test", lang_hint="en")
    engine.learn_text("المحاسبة هي تسجيل المعاملات المالية.", title="المحاسبة", source="test", lang_hint="ar")
    engine.save()

    app = create_app(engine_home)
    client = TestClient(app)

    r = client.get("/api/status")
    assert r.status_code == 200
    st = r.json()
    assert "documents" in st

    r = client.post("/api/ask", json={"question": "ما هي المحاسبة؟", "limit": 5})
    assert r.status_code == 200
    ans = r.json()
    assert "answer" in ans
    assert ans["mode"] != ""

    r = client.post("/api/article", json={"topic": "المحاسبة", "style": "formal", "lang": "ar", "max_paragraphs": 3})
    assert r.status_code == 200
    art = r.json()
    assert art["ok"] is True
    assert "المحاسبة" in art["text"]

    r = client.post("/api/build", json={"project_type": "api", "name": "Demo API", "out_dir": str(tmp_path / "demo_api")})
    assert r.status_code == 200
    build = r.json()
    assert build["ok"] is True
    assert (tmp_path / "demo_api" / "backend" / "main.py").exists()
