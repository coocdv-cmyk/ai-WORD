"""Local web UI for OMEGA-SINGULARITY (FastAPI, CPU-only, no external LLMs)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .engine import OmegaEngine


def create_app(home: str | Path | None = None) -> FastAPI:
    engine = OmegaEngine(home)
    app = FastAPI(title="OMEGA-SINGULARITY CORE", version="1.0")

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        st = engine.status()
        hg = st.get("hypergraph") or {}
        lang = st.get("language") or {}
        st["ui"] = {"ok": True}
        st["documents"] = hg.get("documents", 0)
        st["nodes"] = hg.get("nodes", 0)
        st["edges"] = hg.get("edges", 0)
        st["languages"] = hg.get("languages") or {}
        st["languages_count"] = lang.get("language_count", len(st.get("languages") or {}))
        try:
            from ..utils import dir_size, human_bytes
            hb = dir_size(engine.home)
            st["home_bytes"] = hb
            st["home_bytes_human"] = human_bytes(hb)
        except Exception:
            pass
        return st

    @app.post("/api/ask")
    def ask(req: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            question = str(req.get("question") or "").strip()
            if not question:
                raise ValueError("question is empty")
            limit = int(req.get("limit") or 5)
            return engine.ask(question, limit=limit)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/article")
    def article(req: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            topic = str(req.get("topic") or "").strip()
            if not topic:
                raise ValueError("topic is empty")
            res = engine.write_article(
                topic,
                lang=str(req.get("lang") or "ar"),
                style=str(req.get("style") or "formal"),
                max_paragraphs=int(req.get("max_paragraphs") or 4),
            )
            engine.save()
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/build")
    def build(req: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            project_type = str(req.get("project_type") or "finance_audit")
            name = req.get("name")
            out_dir = req.get("out_dir") or str(
                Path(tempfile.gettempdir()) / "omega_projects" / str(name or project_type).replace(" ", "_").lower()
            )
            res = engine.build_project(project_type, out_dir=out_dir, name=name)
            engine.save()
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/dissect")
    def dissect(req: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            url = str(req.get("url") or "").strip()
            if not url:
                raise ValueError("url is empty")
            result = engine.dissect_site(url, learn=bool(req.get("learn", True)), install_skills=bool(req.get("install_skills", True)), max_assets=int(req.get("max_assets") or 6))
            engine.save()
            return result
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/devour")
    def devour(req: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            from ..swarm.universal_devourer import UniversalDevourer

            topics = req.get("topics") or ["software engineering", "هندسة البرمجيات"]
            languages = req.get("languages") or ["en", "ar"]
            per_topic = max(1, min(int(req.get("per_topic") or 10), 50))
            dev = UniversalDevourer(user_agent=engine.user_agent)
            report = dev.devour_wikipedia_bulk(
                topics=topics,
                languages=languages,
                per_topic=per_topic,
                on_document=lambda doc: engine.learn_text(
                    doc.get("text", ""),
                    title=doc.get("title", ""),
                    source=doc.get("source", "wikipedia"),
                    url=doc.get("final_url") or doc.get("url", ""),
                    topic=doc.get("topic"),
                    lang_hint=doc.get("lang"),
                ),
                learn=True,
            )
            engine.save()
            return {"ok": True, "report": report, "status": status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    return app


INDEX_HTML = r"""<!doctype html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>OMEGA-SINGULARITY CORE</title>
  <style>
    :root{--bg:#0b1020;--panel:#141b2d;--panel2:#10172a;--text:#e8eefc;--muted:#9fb0d0;--accent:#6ee7b7;--accent2:#60a5fa;--danger:#f87171;--border:#24314f}
    *{box-sizing:border-box} body{margin:0;font-family:system-ui,Segoe UI,Arial,sans-serif;background:linear-gradient(180deg,#0b1020,#0a0f1a);color:var(--text)}
    .wrap{max-width:1280px;margin:0 auto;padding:20px}
    .hero{display:flex;justify-content:space-between;gap:16px;align-items:center;margin-bottom:18px}
    .title{font-size:28px;font-weight:800;letter-spacing:.5px}.sub{color:var(--muted);margin-top:6px}
    .badge{padding:8px 12px;border:1px solid var(--border);border-radius:999px;color:var(--accent);background:#0f172a}
    .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
    .card{background:rgba(20,27,45,.95);border:1px solid var(--border);border-radius:16px;padding:16px;box-shadow:0 10px 30px rgba(0,0,0,.2)}
    .card h2{margin:0 0 10px 0;font-size:18px}
    label{display:block;margin:8px 0 6px;color:var(--muted);font-size:13px}
    input,select,textarea,button{width:100%;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:#0d1425;color:var(--text)}
    textarea{min-height:90px;resize:vertical}
    button{cursor:pointer;background:linear-gradient(90deg,#1d4ed8,#059669);border:none;font-weight:700}
    button:hover{filter:brightness(1.08)}
    .row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
    pre{white-space:pre-wrap;background:#09101d;border:1px solid var(--border);padding:12px;border-radius:10px;min-height:90px;max-height:280px;overflow:auto}
    .stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:10px}
    .stat{background:#0d1425;border:1px solid var(--border);border-radius:12px;padding:10px}.stat .k{color:var(--muted);font-size:12px}.stat .v{font-size:20px;font-weight:800;margin-top:4px}
    .muted{color:var(--muted);font-size:13px}
    @media (max-width:900px){.grid,.row,.stats{grid-template-columns:1fr}.hero{flex-direction:column;align-items:flex-start}}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div>
        <div class="title">OMEGA-SINGULARITY CORE</div>
        <div class="sub">واجهة محلية عربية/إنجليزية — بحث معرفي عابر للغات، توليد مقالات، بناء مشاريع، ومراقبة الالتهام (CPU-only / بدون LLM خارجي)</div>
      </div>
      <div class="badge" id="badge">Local Core</div>
    </div>

    <div class="card" style="margin-bottom:16px">
      <h2>مراقب الالتهام الحي / Hyper-Devourer Monitor</h2>
      <div class="stats">
        <div class="stat"><div class="k">Documents</div><div class="v" id="s_docs">-</div></div>
        <div class="stat"><div class="k">Nodes</div><div class="v" id="s_nodes">-</div></div>
        <div class="stat"><div class="k">Languages</div><div class="v" id="s_langs">-</div></div>
        <div class="stat"><div class="k">Home Size</div><div class="v" id="s_size">-</div></div>
      </div>
      <div class="row" style="margin-top:10px">
        <div>
          <label>Topics (comma separated)</label>
          <input id="d_topics" value="software engineering,هندسة البرمجيات,physics,المحاسبة,数学"/>
        </div>
        <div>
          <label>Languages (comma separated)</label>
          <input id="d_langs" value="en,ar,zh,fr,de,es,ru"/>
        </div>
      </div>
      <div class="row">
        <div><label>Per topic (bulk)</label><input id="d_per" type="number" value="10" min="1" max="50"/></div>
        <div style="display:flex;align-items:end"><button onclick="devour()">إطلاق دفعة التهام فورية / Run Bulk Devour</button></div>
      </div>
      <pre id="d_out">Ready.</pre>
    </div>

    <div class="grid">
      <div class="card">
        <h2>المحادثة والبحث المعرفي / Ask & Cross-Lingual Search</h2>
        <label>Question (AR / Egyptian / EN)</label>
        <textarea id="q">ما هي هندسة البرمجيات؟</textarea>
        <div class="row">
          <div><label>Limit</label><input id="q_limit" type="number" value="5" min="1" max="20"/></div>
          <div style="display:flex;align-items:end"><button onclick="ask()">Ask</button></div>
        </div>
        <pre id="q_out"></pre>
      </div>

      <div class="card">
        <h2>استوديو المقالات / Article Studio</h2>
        <label>Topic</label>
        <input id="a_topic" value="هندسة البرمجيات"/>
        <div class="row">
          <div><label>Style</label>
            <select id="a_style"><option value="formal">formal</option><option value="egyptian">egyptian</option><option value="technical">technical</option></select>
          </div>
          <div><label>Language</label><input id="a_lang" value="ar"/></div>
        </div>
        <label>Max paragraphs</label>
        <input id="a_par" type="number" value="4" min="2" max="8"/>
        <button onclick="writeArticle()" style="margin-top:10px">Generate Article</button>
        <pre id="a_out"></pre>
      </div>

      <div class="card">
        <h2>مصنع المشاريع / Project Architect</h2>
        <label>Project type</label>
        <select id="p_type"><option value="finance_audit">finance_audit</option><option value="webapp">webapp</option><option value="api">api</option></select>
        <label>Name</label>
        <input id="p_name" value="Omega Demo Project"/>
        <label>Output dir (optional)</label>
        <input id="p_out" placeholder="leave empty for temp folder"/>
        <button onclick="buildProject()" style="margin-top:10px">Build + Scan</button>
        <pre id="p_out_box"></pre>
      </div>

            <div class="card">
        <h2>?????? ??????? ?????? / Site Dissector</h2>
        <label>URL</label>
        <input id="x_url" value="https://example.com"/>
        <div class="row">
          <div><label>Max assets</label><input id="x_assets" type="number" value="6" min="0" max="20"/></div>
          <div style="display:flex;align-items:end"><button onclick="dissectSite()">Dissect 4 Layers</button></div>
        </div>
        <pre id="x_out"></pre>
      </div>

<div class="card">
        <h2>ملاحظات الصدق / Honest Notes</h2>
        <pre id="notes">- لا يستخدم نماذج LLM خارجية أو أوزان جاهزة.
- البحث/التوليد مبنيان على ذاكرة متعلمة (Hypergraph/HDC/BitNet) وقد يخطئ.
- التحقق bounded (اختبارات/فحص ثابت) وليس إثباتًا رسميًا للأمان أو التفوق.</pre>
        <div class="muted">Tip: Use Arabic or English questions. Cross-lingual retrieval is bounded by stored links/evidence.</div>
      </div>
    </div>
  </div>
<script>
async function jpost(url, body){
  const r = await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const t = await r.text();
  let d; try{d=JSON.parse(t);}catch(e){d={raw:t};}
  if(!r.ok) throw new Error(d.detail || t);
  return d;
}
async function refresh(){
  try{
    const s = await (await fetch('/api/status')).json();
    document.getElementById('s_docs').textContent = s.documents ?? '-';
    document.getElementById('s_nodes').textContent = s.nodes ?? '-';
    const langs = s.languages || (s.language && s.language.languages) || {};
    document.getElementById('s_langs').textContent = Object.keys(langs).length || (s.language ? (s.language.languages_count ?? '-') : '-');
    document.getElementById('s_size').textContent = (s.home_bytes_human || ((s.home_bytes||0)+' B'));
    document.getElementById('badge').textContent = 'Nodes: ' + (s.nodes ?? '?') + ' | Docs: ' + (s.documents ?? '?');
  }catch(e){ console.log(e); }
}
async function ask(){
  const out=document.getElementById('q_out'); out.textContent='...';
  try{
    const d = await jpost('/api/ask',{question:document.getElementById('q').value, limit:parseInt(document.getElementById('q_limit').value||'5',10)});
    out.textContent = `mode: ${d.mode} | confidence: ${d.confidence}\n\n${d.answer}\n\n--- claims ---\n` + (d.claims||[]).slice(0,5).map(c=>`- ${c.statement} (${c.confidence})`).join('\n');
  }catch(e){ out.textContent=String(e); }
}
async function writeArticle(){
  const out=document.getElementById('a_out'); out.textContent='...';
  try{
    const d = await jpost('/api/article',{topic:document.getElementById('a_topic').value, style:document.getElementById('a_style').value, lang:document.getElementById('a_lang').value, max_paragraphs:parseInt(document.getElementById('a_par').value||'4',10)});
    out.textContent = d.text || JSON.stringify(d,null,2);
  }catch(e){ out.textContent=String(e); }
}
async function buildProject(){
  const out=document.getElementById('p_out_box'); out.textContent='...';
  try{
    const d = await jpost('/api/build',{project_type:document.getElementById('p_type').value, name:document.getElementById('p_name').value, out_dir:document.getElementById('p_out').value || null});
    out.textContent = JSON.stringify({ok:d.ok,out_dir:d.out_dir,files:d.file_count,scan:d.scan?.summary}, null, 2);
  }catch(e){ out.textContent=String(e); }
}
async function devour(){
  const out=document.getElementById('d_out'); out.textContent='Running bulk devour...';
  try{
    const topics = document.getElementById('d_topics').value.split(',').map(s=>s.trim()).filter(Boolean);
    const langs = document.getElementById('d_langs').value.split(',').map(s=>s.trim()).filter(Boolean);
    const per = parseInt(document.getElementById('d_per').value||'10',10);
    const d = await jpost('/api/devour',{topics, languages:langs, per_topic:per});
    out.textContent = JSON.stringify({fetched:d.report?.fetched, errors:(d.report?.errors||[]).slice(0,5), docs:d.status?.documents, nodes:d.status?.nodes, size:d.status?.home_bytes_human}, null, 2);
    await refresh();
  }catch(e){ out.textContent=String(e); }
}
async function dissectSite(){
  const out=document.getElementById('x_out'); out.textContent='Dissecting...';
  try{
    const url=document.getElementById('x_url').value;
    const max_assets=parseInt(document.getElementById('x_assets').value||'6',10);
    const d = await jpost('/api/dissect',{url,max_assets,learn:true,install_skills:true});
    out.textContent = JSON.stringify({ok:d.ok,url:d.url,stats:d.stats,stored:d.stored,design:d.layers?.design,api:d.layers?.api?.endpoints?.slice(0,10)}, null, 2);
    await refresh();
  }catch(e){ out.textContent=String(e); }
}
refresh(); setInterval(refresh, 5000);
</script>
</body>
</html>"""
