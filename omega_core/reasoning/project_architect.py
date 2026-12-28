"""Multi-file project architect with bounded static security checks.

Generates small but runnable projects (finance/audit web app by default) and
scans them with AST/pattern checks before delivery.  The scan is static and
bounded: it catches common risky patterns, not all vulnerabilities.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from ..utils import atomic_write_text, normalize_ws, safe_name, utc_now


_HIGH = "high"
_MED = "medium"
_LOW = "low"

_SECRET_RE = re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{6,}['\"]")
_SQL_DYNAMIC_RE = re.compile(r"(?i)(execute|executemany|cursor\.execute)\(\s*(f['\"]|['\"].*['\"]\s*\+|.*%[sd])")
_JS_BAD_RE = re.compile(r"\b(eval\s*\(|new\s+Function\b|document\.write\s*\(|innerHTML\s*=)")
_HTML_INLINE_RE = re.compile(r"\son[a-z]+\s*=", re.I)
_PY_BAD_CALLS = {
    "eval": _HIGH,
    "exec": _HIGH,
    "compile": _MED,
    "os.system": _HIGH,
    "subprocess.Popen": _HIGH,
    "pickle.loads": _HIGH,
    "yaml.load": _HIGH,
}
_PY_BAD_ATTRS = {
    ("os", "system"): _HIGH,
    ("subprocess", "run"): _MED,
    ("subprocess", "Popen"): _HIGH,
    ("subprocess", "call"): _HIGH,
    ("pickle", "loads"): _HIGH,
    ("yaml", "load"): _HIGH,
}


def _write(root: Path, rel: str, text: str) -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, text)
    return rel.replace("\\", "/")


def _scan_python(path: Path, text: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [{"file": path.as_posix(), "line": int(exc.lineno or 1), "severity": _HIGH, "code": "py_syntax", "message": f"SyntaxError: {exc.msg}"}]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in _PY_BAD_CALLS:
                    findings.append({"file": path.as_posix(), "line": node.lineno, "severity": _PY_BAD_CALLS[name], "code": "py_dangerous_call", "message": f"dangerous call: {name}"})
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                key = (node.func.value.id, node.func.attr)
                if key in _PY_BAD_ATTRS:
                    sev = _PY_BAD_ATTRS[key]
                    if key[0] == "subprocess" and key[1] == "run":
                        for kw in node.keywords:
                            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                sev = _HIGH
                    findings.append({"file": path.as_posix(), "line": node.lineno, "severity": sev, "code": "py_dangerous_call", "message": f"dangerous call: {key[0]}.{key[1]}"})
                if node.func.attr == "load" and node.func.value.id == "yaml":
                    safe = any(kw.arg == "Loader" and isinstance(kw.value, ast.Attribute) and kw.value.attr in {"SafeLoader", "CSafeLoader"} for kw in node.keywords)
                    if not safe:
                        findings.append({"file": path.as_posix(), "line": node.lineno, "severity": _HIGH, "code": "py_yaml_unsafe_load", "message": "yaml.load without SafeLoader"})
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _SECRET_RE.search(node.value):
                findings.append({"file": path.as_posix(), "line": getattr(node, "lineno", 1), "severity": _HIGH, "code": "secret_literal", "message": "possible hardcoded secret"})
    for i, line in enumerate(text.splitlines(), 1):
        if _SQL_DYNAMIC_RE.search(line):
            findings.append({"file": path.as_posix(), "line": i, "severity": _HIGH, "code": "sql_dynamic", "message": "possible dynamic SQL execution"})
    return findings


def _scan_js(path: Path, text: str) -> list[dict[str, Any]]:
    findings = []
    for i, line in enumerate(text.splitlines(), 1):
        if _JS_BAD_RE.search(line):
            findings.append({"file": path.as_posix(), "line": i, "severity": _HIGH, "code": "js_dangerous", "message": "dangerous JS pattern (eval/innerHTML/document.write/new Function)"})
        if _SECRET_RE.search(line):
            findings.append({"file": path.as_posix(), "line": i, "severity": _HIGH, "code": "secret_literal", "message": "possible hardcoded secret"})
    return findings


def _scan_html(path: Path, text: str) -> list[dict[str, Any]]:
    findings = []
    for i, line in enumerate(text.splitlines(), 1):
        if _HTML_INLINE_RE.search(line):
            findings.append({"file": path.as_posix(), "line": i, "severity": _MED, "code": "html_inline_handler", "message": "inline event handler"})
    return findings


def scan_project(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    findings: list[dict[str, Any]] = []
    stats = {"files": 0, "python": 0, "js": 0, "html": 0, "other": 0}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        stats["files"] += 1
        suffix = p.suffix.lower()
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if suffix == ".py":
            stats["python"] += 1
            findings.extend(_scan_python(p.relative_to(root), text))
        elif suffix in {".js", ".mjs", ".cjs", ".ts"}:
            stats["js"] += 1
            findings.extend(_scan_js(p.relative_to(root), text))
        elif suffix in {".html", ".htm"}:
            stats["html"] += 1
            findings.extend(_scan_html(p.relative_to(root), text))
        else:
            stats["other"] += 1
            for i, line in enumerate(text.splitlines(), 1):
                if _SECRET_RE.search(line):
                    findings.append({"file": p.relative_to(root).as_posix(), "line": i, "severity": _HIGH, "code": "secret_literal", "message": "possible hardcoded secret"})
    ok = not any(f.get("severity") == _HIGH for f in findings)
    return {
        "ok": ok,
        "findings": findings,
        "stats": stats,
        "verification_kind": "static_analysis_bounded",
        "summary": {
            "high": sum(1 for f in findings if f.get("severity") == _HIGH),
            "medium": sum(1 for f in findings if f.get("severity") == _MED),
            "low": sum(1 for f in findings if f.get("severity") == _LOW),
        },
    }


def _render_custom_rules(spec: dict[str, Any]) -> str:
    rules = spec.get("rules") if isinstance(spec, dict) else None
    if not isinstance(rules, list) or not rules:
        rules = [
            {"name": "flag_large_usd", "field": "amount", "op": "gt", "value": 10000, "severity": "high", "message": "Amount exceeds threshold"},
            {"name": "flag_missing_category", "field": "category", "op": "eq", "value": "", "severity": "medium", "message": "Missing category"},
        ]
    safe = []
    for r in rules:
        if not isinstance(r, dict):
            continue
        name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(r.get("name") or "rule")).strip("_") or "rule"
        field = str(r.get("field") or "amount")
        op = str(r.get("op") or "gt")
        if op not in {"gt", "ge", "lt", "le", "eq", "ne", "contains"}:
            op = "eq"
        value = r.get("value", 0)
        if not isinstance(value, (int, float, str, bool)) and value is not None:
            value = str(value)
        severity = str(r.get("severity") or "medium")
        if severity not in {"high", "medium", "low"}:
            severity = "medium"
        message = str(r.get("message") or "Custom rule matched")
        safe.append({"name": name, "field": field, "op": op, "value": value, "severity": severity, "message": message})
    return "CUSTOM_RULES = " + json.dumps(safe, ensure_ascii=False, indent=2) + "\n"




def _api_templates(name: str, spec: dict[str, Any]) -> dict[str, str]:
    db_py = r'''from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  value TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""

def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn

def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()

def create_app_db(db_path: str | Path) -> sqlite3.Connection:
    conn = connect(db_path)
    init_db(conn)
    return conn

def list_items(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute("SELECT id,name,value,created_at FROM items ORDER BY id DESC").fetchall()]

def create_item(conn: sqlite3.Connection, name: str, value: str = "") -> dict[str, Any]:
    cur = conn.execute("INSERT INTO items(name,value) VALUES (?,?)", (name, value))
    conn.commit()
    row = conn.execute("SELECT id,name,value,created_at FROM items WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row)

def get_item(conn: sqlite3.Connection, item_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT id,name,value,created_at FROM items WHERE id=?", (int(item_id),)).fetchone()
    return dict(row) if row else None
'''
    main_py = r'''from __future__ import annotations
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .db import create_app_db, list_items, create_item, get_item

class ItemIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    value: str = ""

def create_app(db_path: str | Path | None = None) -> FastAPI:
    root = Path(__file__).resolve().parents[1]
    db_path = Path(db_path) if db_path else root / "app.db"
    conn = create_app_db(db_path)
    app = FastAPI(title="Generated API")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "api"}

    @app.get("/api/items")
    def items() -> dict[str, Any]:
        return {"items": list_items(conn)}

    @app.post("/api/items")
    def add_item(item: ItemIn) -> dict[str, Any]:
        return create_item(conn, item.name, item.value)

    @app.get("/api/items/{item_id}")
    def read_item(item_id: int) -> dict[str, Any]:
        row = get_item(conn, item_id)
        if not row:
            raise HTTPException(status_code=404, detail="not found")
        return row
    return app

app = create_app()
'''
    test_py = r'''from __future__ import annotations
from fastapi.testclient import TestClient
from backend.main import create_app

def test_api_crud(tmp_path):
    app = create_app(db_path=tmp_path / "app.db")
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    r = client.post("/api/items", json={"name":"alpha","value":"1"})
    assert r.status_code == 200
    item = r.json()
    assert item["name"] == "alpha"
    assert client.get(f"/api/items/{item['id']}").status_code == 200
    items = client.get("/api/items").json()["items"]
    assert len(items) == 1
'''
    return {
        "README.md": f"# {name}\n\nGenerated API project (FastAPI + SQLite, bounded static verification).\n\n## Run\npython -m pip install -r requirements.txt\npython -m uvicorn backend.main:app --reload\n\n## Tests\npytest -q\n",
        "requirements.txt": "fastapi>=0.110\nuvicorn>=0.27\npydantic>=2.0\npytest>=8.0\nhttpx>=0.27\n",
        "backend/__init__.py": "",
        "backend/db.py": db_py,
        "backend/main.py": main_py,
        "tests/__init__.py": "",
        "tests/test_api.py": test_py,
    }




def _enterprise_platform_templates(name: str, spec: dict[str, Any]) -> dict[str, str]:
    db_py = r'''from __future__ import annotations
import hashlib
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'admin',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS projects (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  owner TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id INTEGER NOT NULL,
  title TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY(project_id) REFERENCES projects(id)
);
CREATE TABLE IF NOT EXISTS audit_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""

def _hash_password(password: str) -> str:
    return hashlib.sha256(("omega::" + str(password)).encode("utf-8")).hexdigest()

def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn

def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()

def create_app_db(db_path: str | Path) -> sqlite3.Connection:
    conn = connect(db_path)
    init_db(conn)
    ensure_default_admin(conn)
    return conn

def ensure_default_admin(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT id FROM users WHERE username=?", ("admin",)).fetchone()
    if row:
        return
    conn.execute("INSERT INTO users(username,password_hash,role) VALUES (?,?,?)", ("admin", _hash_password("admin123"), "admin"))
    conn.commit()

def authenticate(conn: sqlite3.Connection, username: str, password: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT id,username,password_hash,role FROM users WHERE username=?", (username,)).fetchone()
    if not row:
        return None
    if row["password_hash"] != _hash_password(password):
        return None
    return {"id": row["id"], "username": row["username"], "role": row["role"]}

def create_project(conn: sqlite3.Connection, name: str, owner: str) -> dict[str, Any]:
    cur = conn.execute("INSERT INTO projects(name,owner,status) VALUES (?,?,?)", (name, owner, "active"))
    conn.execute("INSERT INTO audit_logs(actor,action,detail) VALUES (?,?,?)", (owner, "create_project", name))
    conn.commit()
    row = conn.execute("SELECT * FROM projects WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row)

def list_projects(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute("SELECT * FROM projects ORDER BY id DESC").fetchall()]

def create_task(conn: sqlite3.Connection, project_id: int, title: str) -> dict[str, Any]:
    cur = conn.execute("INSERT INTO tasks(project_id,title,status) VALUES (?,?,?)", (int(project_id), title, "open"))
    conn.commit()
    row = conn.execute("SELECT * FROM tasks WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row)

def list_tasks(conn: sqlite3.Connection, project_id: int | None = None) -> list[dict[str, Any]]:
    if project_id is None:
        rows = conn.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
    else:
        rows = conn.execute("SELECT * FROM tasks WHERE project_id=? ORDER BY id DESC", (int(project_id),)).fetchall()
    return [dict(r) for r in rows]

def dashboard(conn: sqlite3.Connection) -> dict[str, Any]:
    return {
        "users": int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]),
        "projects": int(conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]),
        "tasks": int(conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]),
        "open_tasks": int(conn.execute("SELECT COUNT(*) FROM tasks WHERE status='open'").fetchone()[0]),
    }
'''
    main_py = r"""from __future__ import annotations
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .db import create_app_db, authenticate, create_project, list_projects, create_task, list_tasks, dashboard

class LoginIn(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)

class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    owner: str = Field(min_length=1, max_length=80)

class TaskIn(BaseModel):
    project_id: int
    title: str = Field(min_length=1, max_length=200)

def create_app(db_path: str | Path | None = None) -> FastAPI:
    root = Path(__file__).resolve().parents[1]
    db_path = Path(db_path) if db_path else root / "enterprise.db"
    conn = create_app_db(db_path)
    app = FastAPI(title="Enterprise Platform")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "enterprise_platform"}

    @app.post("/api/auth/login")
    def login(payload: LoginIn) -> dict[str, Any]:
        user = authenticate(conn, payload.username, payload.password)
        if not user:
            raise HTTPException(status_code=401, detail="invalid credentials")
        return {"ok": True, "user": user, "token": f"session-{user['username']}"}

    @app.get("/api/projects")
    def projects() -> dict[str, Any]:
        return {"projects": list_projects(conn)}

    @app.post("/api/projects")
    def add_project(payload: ProjectIn) -> dict[str, Any]:
        return create_project(conn, payload.name, payload.owner)

    @app.get("/api/tasks")
    def tasks(project_id: int | None = None) -> dict[str, Any]:
        return {"tasks": list_tasks(conn, project_id=project_id)}

    @app.post("/api/tasks")
    def add_task(payload: TaskIn) -> dict[str, Any]:
        return create_task(conn, payload.project_id, payload.title)

    @app.get("/api/dashboard")
    def dashboard_stats() -> dict[str, Any]:
        return dashboard(conn)

    frontend = root / "frontend"
    if frontend.exists():
        app.mount("/static", StaticFiles(directory=str(frontend)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(frontend / "index.html"))
    return app

app = create_app()
"""
    test_py = r"""from __future__ import annotations
from fastapi.testclient import TestClient
from backend.main import create_app

def test_enterprise_platform(tmp_path):
    app = create_app(db_path=tmp_path / "app.db")
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    login = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    assert login.status_code == 200
    p = client.post("/api/projects", json={"name": "Alpha", "owner": "admin"})
    assert p.status_code == 200
    proj = p.json()
    t = client.post("/api/tasks", json={"project_id": proj["id"], "title": "Setup"})
    assert t.status_code == 200
    assert client.get("/api/dashboard").status_code == 200
    assert client.get("/").status_code == 200
"""
    index_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{name}</title><link rel="stylesheet" href="/static/styles.css"/></head>
<body><main class="wrap"><h1>{name}</h1><p class="muted">Enterprise platform (multi-table, auth, dashboard).</p>
<section class="card"><h2>Login</h2><input id="username" value="admin"/><input id="password" value="admin123" type="password"/><button id="login">Login</button><pre id="loginOut"></pre></section>
<section class="card"><h2>Dashboard</h2><button id="refresh">Refresh</button><pre id="dash">...</pre></section>
<section class="card"><h2>Create Project</h2><input id="pname" placeholder="Project name"/><input id="owner" value="admin"/><button id="addProject">Create</button></section>
<section class="card"><h2>Projects & Tasks</h2><pre id="projects">...</pre></section>
</main><script src="/static/app.js"></script></body></html>"""
    app_js = r"""async function refresh(){
  const d = await (await fetch('/api/dashboard')).json();
  document.getElementById('dash').textContent = JSON.stringify(d,null,2);
  const p = await (await fetch('/api/projects')).json();
  document.getElementById('projects').textContent = JSON.stringify(p,null,2);
}
document.getElementById('login').addEventListener('click', async ()=>{
  const username=document.getElementById('username').value; const password=document.getElementById('password').value;
  const r = await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username,password})});
  document.getElementById('loginOut').textContent = await r.text();
});
document.getElementById('addProject').addEventListener('click', async ()=>{
  const name=document.getElementById('pname').value; const owner=document.getElementById('owner').value;
  await fetch('/api/projects',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,owner})});
  await refresh();
});
document.getElementById('refresh').addEventListener('click', refresh);
refresh();"""
    styles = "body{font-family:system-ui,Segoe UI,Arial,sans-serif;background:#0f172a;color:#e5e7eb;margin:0}.wrap{max-width:1000px;margin:24px auto;padding:0 16px}.card{background:#111827;border:1px solid #334155;border-radius:12px;padding:16px;margin:16px 0}input{padding:8px;margin:4px 6px 4px 0;background:#0b1220;color:#e5e7eb;border:1px solid #334155;border-radius:8px}button{padding:8px 14px;border-radius:8px;border:0;background:#2563eb;color:white;font-weight:700;cursor:pointer}pre{white-space:pre-wrap}.muted{color:#94a3b8}\n"
    readme = f"""# {name}

Generated enterprise platform (FastAPI + SQLite + static dashboard).

## Run
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload

Default login: admin / admin123

## Endpoints
- GET /api/health
- POST /api/auth/login
- GET/POST /api/projects
- GET/POST /api/tasks
- GET /api/dashboard
"""
    return {
        "README.md": readme,
        "requirements.txt": "fastapi>=0.110\nuvicorn>=0.27\npydantic>=2.0\npytest>=8.0\nhttpx>=0.27\n",
        "backend/__init__.py": "",
        "backend/db.py": db_py,
        "backend/main.py": main_py,
        "frontend/index.html": index_html,
        "frontend/styles.css": styles,
        "frontend/app.js": app_js,
        "tests/__init__.py": "",
        "tests/test_enterprise.py": test_py,
    }
def _webapp_templates(name: str, spec: dict[str, Any]) -> dict[str, str]:
    t = _api_templates(name, spec)
    t["README.md"] = f"# {name}\n\nGenerated interactive webapp (FastAPI + SQLite + static frontend).\n\n## Run\npython -m pip install -r requirements.txt\npython -m uvicorn backend.main:app --reload\n\nOpen http://127.0.0.1:8000/\n"
    t["backend/main.py"] = r'''from __future__ import annotations
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .db import create_app_db, list_items, create_item, get_item

class ItemIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    value: str = ""

def create_app(db_path: str | Path | None = None) -> FastAPI:
    root = Path(__file__).resolve().parents[1]
    db_path = Path(db_path) if db_path else root / "app.db"
    conn = create_app_db(db_path)
    app = FastAPI(title="Generated WebApp")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "webapp"}

    @app.get("/api/items")
    def items() -> dict[str, Any]:
        return {"items": list_items(conn)}

    @app.post("/api/items")
    def add_item(item: ItemIn) -> dict[str, Any]:
        return create_item(conn, item.name, item.value)

    @app.get("/api/items/{item_id}")
    def read_item(item_id: int) -> dict[str, Any]:
        row = get_item(conn, item_id)
        if not row:
            raise HTTPException(status_code=404, detail="not found")
        return row

    frontend = root / "frontend"
    if frontend.exists():
        app.mount("/static", StaticFiles(directory=str(frontend)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(frontend / "index.html"))
    return app

app = create_app()
'''
    t["frontend/index.html"] = f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"/><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"/>
<title>{name}</title><link rel=\"stylesheet\" href=\"/static/styles.css\"/></head>
<body><main class=\"wrap\"><h1>{name}</h1><p class=\"muted\">Interactive webapp generated locally.</p>
<section class=\"card\"><h2>Add item</h2><input id=\"name\" placeholder=\"name\"/><input id=\"value\" placeholder=\"value\"/>
<button id=\"add\">Add</button></section>
<section class=\"card\"><h2>Items</h2><pre id=\"out\">Loading...</pre></section></main>
<script src=\"/static/app.js\"></script></body></html>"""
    t["frontend/styles.css"] = "body{font-family:system-ui,Segoe UI,Arial,sans-serif;background:#f6f7fb;margin:0}.wrap{max-width:900px;margin:24px auto;padding:0 16px}.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:16px;margin:16px 0}input{padding:8px;margin-right:8px}button{padding:8px 14px}pre{white-space:pre-wrap}.muted{color:#555}\n"
    t["frontend/app.js"] = r"""async function refresh(){ const r=await fetch('/api/items'); const d=await r.json(); document.getElementById('out').textContent = JSON.stringify(d,null,2);} 
document.getElementById('add').addEventListener('click', async ()=>{ const name=document.getElementById('name').value; const value=document.getElementById('value').value; await fetch('/api/items',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,value})}); document.getElementById('name').value=''; document.getElementById('value').value=''; await refresh(); });
refresh();"""
    t["tests/test_api.py"] = r'''from __future__ import annotations
from fastapi.testclient import TestClient
from backend.main import create_app

def test_webapp_api(tmp_path):
    app = create_app(db_path=tmp_path / "app.db")
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    r = client.post("/api/items", json={"name":"alpha","value":"1"})
    assert r.status_code == 200
    assert client.get("/").status_code == 200
'''
    return t
def _finance_audit_templates(name: str, spec: dict[str, Any]) -> dict[str, str]:
    custom_rules = _render_custom_rules(spec)
    readme = (
        f"# {name}\n\n"
        "Generated finance audit project (OMEGA-SINGULARITY CORE phase 2, bounded static verification).\n\n"
        "## What it does\n"
        "- Stores transactions in SQLite (`transactions` / `audit_findings`).\n"
        "- Runs deterministic audit rules (built-ins + declarative custom rules from spec).\n"
        "- Exposes a small FastAPI API and a static HTML/JS dashboard.\n\n"
        "## Run\n```bash\npython -m pip install -r requirements.txt\npython -m uvicorn backend.main:app --reload\n```\n"
        "Open http://127.0.0.1:8000/\n\n## Tests\n```bash\npytest -q\n```\n\n"
        "## Limits\n- Static scan is bounded (AST/pattern checks), not a full security proof.\n- Rules are declarative data; no eval/exec.\n"
    )
    db_py = r'''from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_id TEXT UNIQUE,
    amount REAL NOT NULL,
    currency TEXT NOT NULL,
    category TEXT,
    description TEXT,
    source TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS audit_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_id TEXT,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    details TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def create_app_db(db_path: str | Path) -> sqlite3.Connection:
    conn = connect(db_path)
    init_db(conn)
    return conn


def insert_transactions(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    n = 0
    for row in rows:
        conn.execute(
            "INSERT OR REPLACE INTO transactions (tx_id, amount, currency, category, description, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(row.get("tx_id") or row.get("id") or f"tx-{n+1}"), float(row.get("amount", 0.0)), str(row.get("currency") or "USD"), str(row.get("category") or ""), str(row.get("description") or ""), str(row.get("source") or ""), str(row.get("created_at") or "")),
        )
        n += 1
    conn.commit()
    return n


def list_transactions(conn: sqlite3.Connection, limit: int = 500) -> list[dict[str, Any]]:
    cur = conn.execute("SELECT tx_id, amount, currency, category, description, source, created_at FROM transactions ORDER BY id DESC LIMIT ?", (int(limit),))
    return [dict(r) for r in cur.fetchall()]


def clear_findings(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM audit_findings")
    conn.commit()


def insert_finding(conn: sqlite3.Connection, finding: dict[str, Any]) -> None:
    conn.execute(
        "INSERT INTO audit_findings (tx_id, rule_name, severity, message, details) VALUES (?, ?, ?, ?, ?)",
        (str(finding.get("tx_id") or ""), str(finding.get("rule_name") or ""), str(finding.get("severity") or "medium"), str(finding.get("message") or ""), json.dumps(finding.get("details") or {}, ensure_ascii=False)),
    )
    conn.commit()


def list_findings(conn: sqlite3.Connection, limit: int = 500) -> list[dict[str, Any]]:
    cur = conn.execute("SELECT tx_id, rule_name, severity, message, details, created_at FROM audit_findings ORDER BY id DESC LIMIT ?", (int(limit),))
    rows = []
    for r in cur.fetchall():
        d = dict(r)
        try:
            d["details"] = json.loads(d.get("details") or "{}")
        except Exception:
            d["details"] = {}
        rows.append(d)
    return rows


def summary(conn: sqlite3.Connection) -> dict[str, Any]:
    tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    total = conn.execute("SELECT COALESCE(SUM(amount), 0) FROM transactions").fetchone()[0]
    finding_count = conn.execute("SELECT COUNT(*) FROM audit_findings").fetchone()[0]
    by_sev = {}
    for row in conn.execute("SELECT severity, COUNT(*) AS c FROM audit_findings GROUP BY severity").fetchall():
        by_sev[str(row[0])] = int(row[1])
    return {"transactions": int(tx_count), "total_amount": float(total), "findings": int(finding_count), "findings_by_severity": by_sev}
'''
    audit_py = r'''from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable

from .custom_rules import CUSTOM_RULES


def _num(value: Any) -> float | None:
    try:
        n = float(value)
    except Exception:
        return None
    if not math.isfinite(n):
        return None
    return n


def _op(left: Any, op: str, right: Any) -> bool:
    if op == "contains":
        return str(right).lower() in str(left).lower()
    ln = _num(left)
    rn = _num(right)
    if op in {"gt", "ge", "lt", "le"} and ln is not None and rn is not None:
        return {"gt": ln > rn, "ge": ln >= rn, "lt": ln < rn, "le": ln <= rn}[op]
    if op == "eq":
        return str(left) == str(right)
    if op == "ne":
        return str(left) != str(right)
    return False


def evaluate_custom_rules(tx: dict[str, Any], rules: Iterable[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for rule in (rules if rules is not None else CUSTOM_RULES):
        if not isinstance(rule, dict):
            continue
        field = str(rule.get("field") or "amount")
        op = str(rule.get("op") or "eq")
        value = rule.get("value")
        if _op(tx.get(field), op, value):
            findings.append({"tx_id": str(tx.get("tx_id") or tx.get("id") or ""), "rule_name": str(rule.get("name") or "custom_rule"), "severity": str(rule.get("severity") or "medium"), "message": str(rule.get("message") or "Custom rule matched"), "details": {"field": field, "op": op, "value": value, "actual": tx.get(field)}})
    return findings


def compute_summary(transactions: list[dict[str, Any]], findings: list[dict[str, Any]]) -> dict[str, Any]:
    amounts = [n for n in (_num(t.get("amount")) for t in transactions) if n is not None]
    total = float(sum(amounts))
    by_sev = Counter(str(f.get("severity") or "medium") for f in findings)
    by_rule = Counter(str(f.get("rule_name") or "") for f in findings)
    return {"transaction_count": len(transactions), "total_amount": total, "average_amount": (total / len(amounts)) if amounts else 0.0, "max_amount": max(amounts) if amounts else 0.0, "min_amount": min(amounts) if amounts else 0.0, "finding_count": len(findings), "findings_by_severity": dict(by_sev), "findings_by_rule": dict(by_rule)}


def audit_transactions(transactions: list[dict[str, Any]], thresholds: dict[str, Any] | None = None, custom_rules: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    thresholds = dict(thresholds or {})
    large_amount = float(thresholds.get("large_amount", 10000.0))
    split_window = float(thresholds.get("split_window", large_amount))
    outlier_factor = float(thresholds.get("outlier_factor", 4.0))
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    amounts = [abs(n) for n in (_num(t.get("amount")) for t in transactions) if n is not None]
    mean = (sum(amounts) / len(amounts)) if amounts else 0.0
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for tx in transactions:
        tx_id = str(tx.get("tx_id") or tx.get("id") or "")
        amount = _num(tx.get("amount"))
        currency = str(tx.get("currency") or "USD")
        category = str(tx.get("category") or "")
        desc = str(tx.get("description") or "")
        if amount is None:
            findings.append({"tx_id": tx_id, "rule_name": "invalid_amount", "severity": "high", "message": "Amount is not a finite number", "details": {"amount": tx.get("amount")}})
            continue
        if amount < 0:
            findings.append({"tx_id": tx_id, "rule_name": "negative_amount", "severity": "high", "message": "Negative amount", "details": {"amount": amount}})
        if abs(amount) >= large_amount:
            findings.append({"tx_id": tx_id, "rule_name": "large_amount", "severity": "high", "message": "Amount exceeds large-amount threshold", "details": {"amount": amount, "threshold": large_amount}})
        if not category.strip():
            findings.append({"tx_id": tx_id, "rule_name": "missing_category", "severity": "medium", "message": "Transaction is missing category", "details": {}})
        if mean > 0 and abs(amount) >= mean * outlier_factor and abs(amount) < large_amount:
            findings.append({"tx_id": tx_id, "rule_name": "outlier_amount", "severity": "medium", "message": "Amount is an outlier vs batch mean", "details": {"amount": amount, "mean": mean, "factor": outlier_factor}})
        dup_key = (tx_id, f"{amount:.2f}", currency)
        if tx_id and dup_key in seen:
            findings.append({"tx_id": tx_id, "rule_name": "duplicate_payment", "severity": "high", "message": "Duplicate transaction id/amount/currency", "details": {"currency": currency, "amount": amount}})
        else:
            seen.add(dup_key)
        by_key.setdefault((desc.strip().lower(), currency), []).append({"tx_id": tx_id, "amount": amount})
        findings.extend(evaluate_custom_rules(tx, rules=custom_rules))
    for (desc, currency), items in by_key.items():
        if not desc or len(items) < 2:
            continue
        small = [x for x in items if abs(x["amount"]) < split_window]
        total = sum(x["amount"] for x in small)
        if len(small) >= 2 and total >= split_window:
            for x in small:
                findings.append({"tx_id": str(x["tx_id"]), "rule_name": "split_transaction", "severity": "medium", "message": "Possible split transactions sharing description", "details": {"description": desc, "currency": currency, "group_total": total, "count": len(small)}})
    return {"ok": True, "findings": findings, "summary": compute_summary(transactions, findings), "thresholds": {"large_amount": large_amount, "split_window": split_window, "outlier_factor": outlier_factor}}
'''
    main_py = r'''from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .audit import audit_transactions
from .custom_rules import CUSTOM_RULES
from .db import clear_findings, create_app_db, insert_finding, insert_transactions, list_findings, list_transactions, summary


class TransactionIn(BaseModel):
    tx_id: str = Field(min_length=1, max_length=128)
    amount: float
    currency: str = Field(default="USD", min_length=1, max_length=16)
    category: str = ""
    description: str = ""
    source: str = ""
    created_at: str = ""

    def clean(self) -> dict[str, Any]:
        if not math.isfinite(self.amount):
            raise ValueError("amount must be finite")
        return self.model_dump()


class AuditRequest(BaseModel):
    transactions: list[TransactionIn] = Field(default_factory=list)
    thresholds: dict[str, Any] = Field(default_factory=dict)
    persist: bool = True


def create_app(db_path: str | Path | None = None) -> FastAPI:
    root = Path(__file__).resolve().parents[1]
    db_path = Path(db_path) if db_path else root / "audit.db"
    conn = create_app_db(db_path)
    app = FastAPI(title="Finance Audit")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "finance-audit", "db": str(db_path)}

    @app.get("/api/rules")
    def rules() -> dict[str, Any]:
        return {"builtin": ["large_amount", "duplicate_payment", "split_transaction", "negative_amount", "missing_category", "outlier_amount", "invalid_amount"], "custom_rules": CUSTOM_RULES}

    @app.post("/api/transactions")
    def add_transactions(items: list[TransactionIn]) -> dict[str, Any]:
        rows = []
        for item in items:
            try:
                rows.append(item.clean())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        count = insert_transactions(conn, rows)
        return {"ok": True, "inserted": count}

    @app.get("/api/transactions")
    def get_transactions(limit: int = 200) -> dict[str, Any]:
        return {"items": list_transactions(conn, limit=limit)}

    @app.post("/api/audit")
    def run_audit(req: AuditRequest) -> dict[str, Any]:
        rows = []
        for item in req.transactions:
            try:
                rows.append(item.clean())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if req.persist and rows:
            insert_transactions(conn, rows)
        if not rows:
            rows = list_transactions(conn, limit=1000)
        result = audit_transactions(rows, thresholds=req.thresholds, custom_rules=CUSTOM_RULES)
        if req.persist:
            clear_findings(conn)
            for finding in result["findings"]:
                insert_finding(conn, finding)
        return result

    @app.get("/api/findings")
    def get_findings(limit: int = 200) -> dict[str, Any]:
        return {"items": list_findings(conn, limit=limit)}

    @app.get("/api/summary")
    def get_summary() -> dict[str, Any]:
        return summary(conn)

    frontend = root / "frontend"
    if frontend.exists():
        app.mount("/static", StaticFiles(directory=str(frontend)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(frontend / "index.html"))

    return app


app = create_app()
'''
    index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{name}</title>
  <link rel="stylesheet" href="/static/styles.css" />
</head>
<body>
  <main class="wrap">
    <h1>{name}</h1>
    <p class="muted">Bounded finance audit demo generated locally. No eval, no dynamic SQL.</p>
    <section class="card">
      <h2>Transactions (JSON array)</h2>
      <textarea id="txInput" rows="10">[
  {{"tx_id":"t1","amount":1200,"currency":"USD","category":"ops","description":"office supplies"}},
  {{"tx_id":"t2","amount":15000,"currency":"USD","category":"transfer","description":"large transfer"}},
  {{"tx_id":"t2","amount":15000,"currency":"USD","category":"transfer","description":"large transfer"}}
]</textarea>
      <div class="row">
        <button id="runBtn">Run audit</button>
        <button id="loadBtn" class="secondary">Load summary</button>
      </div>
    </section>
    <section class="card">
      <h2>Result</h2>
      <pre id="result">Ready.</pre>
    </section>
  </main>
  <script src="/static/app.js"></script>
</body>
</html>
"""
    app_js = r'''async function postJSON(url, body) {
  const res = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || JSON.stringify(data));
  return data;
}
async function getJSON(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || JSON.stringify(data));
  return data;
}
function show(obj) {
  document.getElementById('result').textContent = JSON.stringify(obj, null, 2);
}
document.getElementById('runBtn').addEventListener('click', async () => {
  try {
    const txs = JSON.parse(document.getElementById('txInput').value || '[]');
    const data = await postJSON('/api/audit', {transactions: txs, thresholds: {large_amount: 10000}, persist: true});
    show(data);
  } catch (err) {
    show({error: String(err && err.message ? err.message : err)});
  }
});
document.getElementById('loadBtn').addEventListener('click', async () => {
  try {
    const [summary, findings] = await Promise.all([getJSON('/api/summary'), getJSON('/api/findings?limit=50')]);
    show({summary, findings});
  } catch (err) {
    show({error: String(err && err.message ? err.message : err)});
  }
});
'''
    test_py = r'''from __future__ import annotations

from fastapi.testclient import TestClient

from backend.audit import audit_transactions
from backend.main import create_app


def test_audit_rules_detect_core_issues():
    txs = [
        {"tx_id": "t1", "amount": 1200, "currency": "USD", "category": "ops", "description": "normal"},
        {"tx_id": "t2", "amount": 15000, "currency": "USD", "category": "transfer", "description": "large"},
        {"tx_id": "t2", "amount": 15000, "currency": "USD", "category": "transfer", "description": "large"},
        {"tx_id": "t3", "amount": -5, "currency": "USD", "category": "oops", "description": "refund"},
        {"tx_id": "t4", "amount": 100, "currency": "USD", "category": "", "description": "misc"},
    ]
    report = audit_transactions(txs, thresholds={"large_amount": 10000})
    rules = {f["rule_name"] for f in report["findings"]}
    assert "large_amount" in rules
    assert "duplicate_payment" in rules
    assert "negative_amount" in rules
    assert "missing_category" in rules
    assert report["summary"]["transaction_count"] == 5


def test_api_audit_and_summary(tmp_path):
    app = create_app(db_path=tmp_path / "audit.db")
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    payload = {
        "transactions": [
            {"tx_id": "a1", "amount": 500, "currency": "USD", "category": "sales", "description": "ok"},
            {"tx_id": "a2", "amount": 20000, "currency": "USD", "category": "sales", "description": "big"}
        ],
        "thresholds": {"large_amount": 10000},
        "persist": True,
    }
    res = client.post("/api/audit", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["summary"]["finding_count"] >= 1
    summary = client.get("/api/summary")
    assert summary.status_code == 200
    assert summary.json()["transactions"] == 2
'''
    return {
        "README.md": readme,
        "requirements.txt": "fastapi>=0.110\nuvicorn>=0.27\npydantic>=2.0\npytest>=8.0\nhttpx>=0.27\n",
        "backend/__init__.py": "",
        "backend/custom_rules.py": custom_rules,
        "backend/db.py": db_py,
        "backend/audit.py": audit_py,
        "backend/main.py": main_py,
        "frontend/index.html": index_html,
        "frontend/styles.css": "body{font-family:system-ui,Segoe UI,Arial,sans-serif;background:#f6f7fb;color:#1a1a1a;margin:0}.wrap{max-width:980px;margin:24px auto;padding:0 16px}.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:16px;margin:16px 0}textarea{width:100%;font-family:ui-monospace,Consolas,monospace;font-size:14px;padding:10px;border:1px solid #bbb;border-radius:8px}button{padding:10px 16px;border:0;border-radius:8px;background:#1f6feb;color:#fff;cursor:pointer}button.secondary{background:#555;margin-left:8px}.row{margin-top:10px}pre{white-space:pre-wrap;word-break:break-word;background:#fafafa;padding:12px;border-radius:8px;border:1px solid #eee}.muted{color:#555}\n",
        "frontend/app.js": app_js,
        "tests/__init__.py": "",
        "tests/test_audit.py": test_py,
    }


class ProjectArchitect:
    """Generate a small multi-file project and run bounded static checks."""

    def _merge_blueprints(self, templates: dict[str, str], spec: dict[str, Any]) -> dict[str, str]:
        """Merge dissected design/code blueprints into generated templates (bounded)."""
        templates = dict(templates)
        blueprints = spec.get("blueprints") or []
        if not isinstance(blueprints, list):
            blueprints = []
        css_tokens = []
        js_snippets = []
        for bp in blueprints[:5]:
            if not isinstance(bp, dict):
                continue
            design = bp.get("design") or {}
            for c in (design.get("colors") or [])[:8]:
                css_tokens.append(str(c))
            for f in (design.get("fonts") or [])[:4]:
                css_tokens.append(f"font:{f}")
            for snip in (bp.get("code_snippets") or [])[:2]:
                if isinstance(snip, str) and len(snip) < 2000:
                    js_snippets.append(snip)
        # apply to frontend css/js when present
        css_key = "frontend/styles.css"
        if css_key in templates and css_tokens:
            extra = "\n/* Blueprint tokens (dissected): " + ", ".join(css_tokens[:20]) + " */\n"
            templates[css_key] = templates[css_key] + extra
        js_key = "frontend/app.js"
        if js_key in templates and js_snippets:
            templates[js_key] = templates[js_key] + "\n// Blueprint code hints (dissected)\n" + "\n".join(f"// {line[:180]}" for s in js_snippets for line in str(s).splitlines()[:3]) + "\n"
        return templates

    def build(self, project_type: str = "finance_audit", out_dir: str | Path = ".",
              *, name: str | None = None, spec: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = dict(spec or {})
        project_type = (project_type or "finance_audit").strip().lower()
        name = normalize_ws(name or spec.get("name") or project_type.replace("_", " ").title())
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        if project_type in {"finance_audit", "audit", "finance"}:
            project_type = "finance_audit"
            templates = _finance_audit_templates(name, spec)
            endpoints = ["/api/health", "/api/rules", "/api/transactions", "/api/audit", "/api/findings", "/api/summary"]
        elif project_type in {"api", "fastapi", "service"}:
            project_type = "api"
            templates = _api_templates(name, spec)
            endpoints = ["/api/health", "/api/items", "/api/items/{item_id}"]
        elif project_type in {"webapp", "web", "site"}:
            project_type = "webapp"
            templates = _webapp_templates(name, spec)
            endpoints = ["/api/health", "/api/items", "/api/items/{item_id}", "/"]
        elif project_type in {"enterprise_platform", "enterprise", "platform"}:
            project_type = "enterprise_platform"
            templates = _enterprise_platform_templates(name, spec)
            endpoints = ["/api/health", "/api/auth/login", "/api/projects", "/api/tasks", "/api/dashboard", "/"]
        else:
            project_type = "finance_audit"
            templates = _finance_audit_templates(name, spec)
            endpoints = ["/api/health", "/api/rules", "/api/transactions", "/api/audit", "/api/findings", "/api/summary"]
        templates = self._merge_blueprints(templates, spec)
        files = []
        for rel, content in templates.items():
            files.append(_write(root, rel, content))
        scan = scan_project(root)
        total_bytes = sum((root / f).stat().st_size for f in files if (root / f).exists())
        report = {
            "ok": bool(scan["ok"]),
            "name": name,
            "project_type": project_type,
            "out_dir": str(root),
            "files": files,
            "file_count": len(files),
            "total_bytes": int(total_bytes),
            "scan": scan,
            "endpoints": endpoints,
            "blueprints_merged": len(spec.get("blueprints") or []),
            "created": utc_now(),
            "verification_kind": "static_analysis_bounded",
        }
        report_path = root / "build_report.json"
        atomic_write_text(report_path, json.dumps(report, ensure_ascii=False, indent=2))
        report["build_report"] = str(report_path)
        return report
