from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from omega_core.runtime.engine import OmegaEngine
from omega_core.runtime.web_ui import create_app
from omega_core.swarm.site_dissector import SiteDissector
from omega_core.reasoning.project_architect import ProjectArchitect


def _site_handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if url.endswith("/"):
        html = """<!doctype html>
<html><head>
  <title>Demo Platform</title>
  <link rel="stylesheet" href="/static/app.css">
  <style>
    body { font-family: Inter, Arial, sans-serif; background: #0f172a; color: #e2e8f0; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .flex { display: flex; justify-content: space-between; align-items: center; }
    @keyframes fadeIn { from { opacity: 0 } to { opacity: 1 } }
    .card { transition: transform .2s ease; animation: fadeIn .3s ease; }
  </style>
</head>
<body>
  <h1>Demo Platform</h1>
  <p>This platform helps teams manage projects and analytics.</p>
  <canvas id="c"></canvas>
  <script src="/static/app.js"></script>
  <script>
    const api = { users: "/api/users", projects: "/v1/projects", gql: "/graphql" };
    fetch('/api/users').then(r=>r.json());
    const schema = {"type":"object","properties":{"id":{"type":"number"},"name":{"type":"string"}}};
    const scene = new THREE.Scene();
  </script>
</body></html>"""
        return httpx.Response(200, text=html, headers={"content-type": "text/html; charset=utf-8"})
    if url.endswith("/static/app.css"):
        css = "body{color:#112233;background:rgb(10,20,30);} .btn{font-family:'Roboto',sans-serif;display:flex;}"
        return httpx.Response(200, text=css, headers={"content-type": "text/css"})
    if url.endswith("/static/app.js"):
        js = """
export function add(a,b){ return a+b; }
async function loadUsers(){ const r = await fetch('/api/users'); return r.json(); }
const payload = {"id":1,"name":"demo"};
"""
        return httpx.Response(200, text=js, headers={"content-type": "application/javascript"})
    if "/api/users" in url:
        return httpx.Response(200, json={"users": [{"id": 1, "name": "Alice"}]})
    return httpx.Response(404, text="not found")


def test_site_dissector_four_layers_and_storage(tmp_path: Path):
    transport = httpx.MockTransport(_site_handler)
    engine = OmegaEngine(tmp_path / "home")
    dissector = SiteDissector(transport=transport, allow_private=True, max_assets=4)

    async def run():
        return await dissector.dissect("https://example.test/")

    import asyncio
    result = asyncio.run(run())
    assert result["ok"] is True
    layers = result["layers"]
    # design layer
    assert any("#0f172a".lower() in c.lower() or "rgb(" in c.lower() for c in layers["design"]["colors"])
    assert any("Inter" in f or "Roboto" in f for f in layers["design"]["fonts"])
    assert layers["design"]["layout"]
    assert layers["design"]["animations"]
    assert layers["design"]["has_3d"] is True
    # code layer
    assert layers["code"]["patterns"]
    # api layer
    assert any("/api/users" in e for e in layers["api"]["endpoints"])
    assert any("/v1/projects" in e for e in layers["api"]["endpoints"])
    assert layers["api"]["graphql"]
    # knowledge layer
    assert isinstance(layers["knowledge"]["claims"], list)
    assert "demo platform" in layers["knowledge"]["text"].lower()

    # store via engine
    res2 = engine.dissect_site.__wrapped__ if False else None
    # call engine.dissect_site using monkeypatched dissector by setting engine method environment
    # simpler: call internal flow manually
    stored = engine.hg.add_node("design_blueprint", result["blueprint"]["url"], data=result["blueprint"])
    assert stored
    engine.learn_text(layers["knowledge"]["text"], title="Demo", source="site_dissection", url=result["url"])
    engine.save()
    status = engine.status()
    assert status["hypergraph"]["nodes"] >= 2


def test_engine_dissect_site_and_evolve_once(tmp_path: Path, monkeypatch):
    transport = httpx.MockTransport(_site_handler)
    engine = OmegaEngine(tmp_path / "home")

    # monkeypatch SiteDissector used by engine to use mock transport
    import omega_core.runtime.engine as eng_mod
    real_SD = eng_mod.SiteDissector
    class SD(real_SD):
        def __init__(self, *a, **k):
            k["transport"] = transport
            k["allow_private"] = True
            super().__init__(*a, **k)
    monkeypatch.setattr(eng_mod, "SiteDissector", SD)

    # monkeypatch devourers inside evolve_once to avoid real network
    import omega_core.swarm.universal_devourer as ud
    class FakeDev(ud.UniversalDevourer):
        def devour_wikipedia_bulk(self, *a, **k):
            on_document = k.get("on_document")
            if on_document:
                on_document({"title":"Physics","text":"Physics studies matter and energy. Energy causes motion.","source":"wikipedia","url":"https://example.test/wiki/Physics","lang":"en","topic":"physics"})
            return {"fetched":1, "documents":[{"title":"Physics"}], "errors":[]}
        def devour_arxiv_bulk(self, *a, **k):
            on_document = k.get("on_document")
            if on_document:
                on_document({"title":"Paper","text":"This paper studies algorithms. Algorithms improve systems.","source":"arxiv","url":"https://arxiv.org/abs/1","lang":"en","topic":"algorithms"})
            return {"fetched":1, "documents":[{"title":"Paper"}], "errors":[]}
    monkeypatch.setattr(eng_mod, "UniversalDevourer", FakeDev)

    res = engine.dissect_site("https://example.test/", learn=True, install_skills=False, max_assets=4)
    assert res["ok"] is True
    assert res["layers"]["design"]["has_3d"] is True
    assert res["stored"]["blueprint_node"]

    evo = engine.evolve_once(topics=["physics"], languages=["en"], urls=["https://example.test/"], train_steps=0)
    assert evo["ok"] is True
    assert "compact" in evo
    assert evo["status"]["hypergraph"]["nodes"] >= 2


def test_enterprise_platform_build_and_scan(tmp_path: Path):
    arch = ProjectArchitect()
    rep = arch.build("enterprise_platform", out_dir=tmp_path / "ent", name="Enterprise Platform", spec={})
    assert rep["ok"] is True
    assert rep["project_type"] == "enterprise_platform"
    assert rep["scan"]["summary"]["high"] == 0
    assert rep["endpoints"] == ["/api/health", "/api/auth/login", "/api/projects", "/api/tasks", "/api/dashboard", "/"]
    for p in (tmp_path / "ent").rglob("*.py"):
        ast.parse(p.read_text(encoding="utf-8"))


def test_web_ui_dissect_endpoint(tmp_path: Path, monkeypatch):
    transport = httpx.MockTransport(_site_handler)
    engine_home = tmp_path / "home"
    engine = OmegaEngine(engine_home)
    engine.save()

    import omega_core.runtime.engine as eng_mod
    real_SD = eng_mod.SiteDissector
    class SD(real_SD):
        def __init__(self, *a, **k):
            k["transport"] = transport
            k["allow_private"] = True
            super().__init__(*a, **k)
    monkeypatch.setattr(eng_mod, "SiteDissector", SD)

    app = create_app(engine_home)
    client = TestClient(app)
    r = client.post("/api/dissect", json={"url": "https://example.test/", "max_assets": 4, "learn": True, "install_skills": False})
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert "design" in data["layers"]
    assert "code" in data["layers"]
    assert "api" in data["layers"]
    assert "knowledge" in data["layers"]


def test_evolve_once_self_check_and_compaction(tmp_path: Path, monkeypatch):
    engine = OmegaEngine(tmp_path / "home")
    engine.learn_text("Physics studies matter and energy. Energy causes motion.", title="Physics", source="test")

    import omega_core.runtime.engine as eng_mod
    class FakeDev(eng_mod.UniversalDevourer.__class__ if False else object):
        pass
    # monkeypatch bulk sources to no-network
    import omega_core.swarm.universal_devourer as ud
    class FakeDev2(ud.UniversalDevourer):
        def devour_wikipedia_bulk(self, *a, **k):
            return {"fetched": 0, "documents": [], "errors": []}
        def devour_arxiv_bulk(self, *a, **k):
            return {"fetched": 0, "documents": [], "errors": []}
    monkeypatch.setattr(eng_mod, "UniversalDevourer", FakeDev2)

    rep = engine.evolve_once(topics=["physics"], languages=["en"], urls=[], train_steps=0)
    assert rep["ok"] is True
    assert "self_check" in rep
    assert rep["self_check"]["ok"] is True
    assert "compact" in rep
