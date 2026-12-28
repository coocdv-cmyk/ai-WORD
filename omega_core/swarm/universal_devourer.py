"""Universal devourer: multilingual web crawl, Wikipedia, and code-repo ingestion.

Extends :class:`SwarmDevourer` with:
- Wikipedia API client (summary/extract/search/langlinks) usable with httpx.MockTransport
- local/GitHub repository ingestion that extracts runnable Python skills and
  records JS/HTML/SQL/Python patterns as permanent code_pattern nodes
- autonomous curiosity loop (auto-learn) that follows topics/languages
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import html as html_lib
import json
import os
import re
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote, urlsplit

import httpx

from ..memory.text import content_tokens, extract_claims, normalize_space, tokenize
from ..reasoning.sandbox import Sandbox, static_check
from ..utils import sha256_hex, utc_now
from .crawler import SwarmDevourer
from .extract_web import canonicalize_url, extract_content

_SAFE_PY_IMPORTS = {
    "math", "cmath", "itertools", "functools", "collections", "heapq", "bisect",
    "fractions", "decimal", "statistics", "operator", "re", "string", "typing",
    "random", "numbers",
}
_JS_DANGEROUS = ("eval(", "new Function", "Function(", "innerHTML", "outerHTML", "document.write",
                 "setTimeout(\"", "setTimeout('", "child_process", "require('fs')")
_SQL_DANGEROUS_RE = re.compile(r"\b(drop\s+table|delete\s+from\b(?![\s\S]*\bwhere\b)|truncate\s+table)\b", re.I)


def _github_parts(url: str) -> dict[str, str] | None:
    try:
        p = urlsplit(url)
    except Exception:
        return None
    host = (p.hostname or "").lower()
    if host not in {"github.com", "www.github.com"}:
        return None
    parts = [x for x in p.path.strip("/").split("/") if x]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1].removesuffix(".git")
    ref = "main"
    if len(parts) >= 4 and parts[2] in {"tree", "blob"}:
        ref = parts[3]
    return {"owner": owner, "repo": repo, "ref": ref}


class WikipediaClient:
    """Tiny Wikipedia API client; transport/base_url are injectable for tests."""

    def __init__(self, lang: str = "en", *, base_url: str | None = None,
                 timeout: float = 10.0, transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
                 user_agent: str = "OmegaSingularityBot/1.0 (https://github.com/coocdv-cmyk/ai-WORD; research@example.org) OmegaCore/2.0"):
        self.lang = (lang or "en").strip().lower()
        if base_url:
            self.base_url = base_url.rstrip("/")
        else:
            self.base_url = f"https://{self.lang}.wikipedia.org"
        self.timeout = float(timeout)
        self.transport = transport
        self.headers = {"User-Agent": user_agent, "Accept": "application/json,text/plain,*/*"}

    def _url(self, path: str) -> str:
        if "{lang}" in self.base_url:
            return self.base_url.replace("{lang}", self.lang).rstrip("/") + path
        return self.base_url.rstrip("/") + path

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self.timeout, headers=self.headers, transport=self.transport, follow_redirects=True)

    def _aclient(self) -> httpx.AsyncClient:
        # For async tests we accept an AsyncBaseTransport; if a sync transport was passed, fall back to sync via wrapper.
        transport = self.transport
        return httpx.AsyncClient(timeout=self.timeout, headers=self.headers, transport=transport, follow_redirects=True)

    def summary(self, title: str) -> dict[str, Any] | None:
        url = self._url(f"/api/rest_v1/page/summary/{quote(str(title).replace(' ', '_'), safe='')}")
        try:
            with self._client() as c:
                r = c.get(url)
        except Exception as exc:
            raise RuntimeError(f"wikipedia summary failed: {exc}") from exc
        if r.status_code == 404:
            return None
        if r.status_code in {403, 429} or r.status_code >= 500:
            raise RuntimeError(f"wikipedia summary HTTP {r.status_code}: {(r.text or '')[:200]}")
        r.raise_for_status()
        data = r.json()
        return {
            "title": data.get("title") or title,
            "extract": data.get("extract") or "",
            "url": ((data.get("content_urls") or {}).get("desktop") or {}).get("page") or data.get("canonicalurl") or url,
            "lang": data.get("lang") or self.lang,
            "description": data.get("description") or "",
            "source": "wikipedia",
        }

    def extract(self, title: str) -> dict[str, Any] | None:
        # Action API extract (plaintext).
        params = {
            "action": "query", "prop": "extracts|info", "explaintext": 1, "redirects": 1,
            "inprop": "url", "format": "json", "titles": title,
        }
        url = self._url("/w/api.php")
        try:
            with self._client() as c:
                r = c.get(url, params=params)
        except Exception as exc:
            raise RuntimeError(f"wikipedia extract failed: {exc}") from exc
        if r.status_code == 404:
            return None
        if r.status_code in {403, 429} or r.status_code >= 500:
            raise RuntimeError(f"wikipedia extract HTTP {r.status_code}: {(r.text or '')[:200]}")
        r.raise_for_status()
        data = r.json()
        pages = ((data.get("query") or {}).get("pages") or {})
        for _, page in pages.items():
            if page.get("missing") is not None:
                return None
            return {
                "title": page.get("title") or title,
                "extract": page.get("extract") or "",
                "url": page.get("fullurl") or page.get("canonicalurl") or "",
                "lang": self.lang,
                "pageid": page.get("pageid"),
                "source": "wikipedia",
            }
        return None

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        params = {
            "action": "query", "list": "search", "srsearch": query, "srlimit": max(1, int(limit)),
            "format": "json", "utf8": 1,
        }
        url = self._url("/w/api.php")
        try:
            with self._client() as c:
                r = c.get(url, params=params)
        except Exception as exc:
            raise RuntimeError(f"wikipedia search failed: {exc}") from exc
        if r.status_code == 404:
            return []
        if r.status_code in {403, 429} or r.status_code >= 500:
            raise RuntimeError(f"wikipedia search HTTP {r.status_code}: {(r.text or '')[:200]}")
        r.raise_for_status()
        data = r.json()
        out = []
        for item in ((data.get("query") or {}).get("search") or []):
            raw_title = item.get("title")
            if isinstance(raw_title, list):
                raw_title = raw_title[0] if raw_title else None
            title = str(raw_title).strip() if raw_title is not None else ""
            if title:
                snippet = item.get("snippet") or ""
                if isinstance(snippet, list):
                    snippet = " ".join(str(x) for x in snippet)
                out.append({"title": title, "snippet": normalize_space(re.sub("<[^>]+>", " ", str(snippet))),
                            "lang": self.lang, "source": "wikipedia_search"})
        return out

    def langlinks(self, title: str, limit: int = 20) -> list[dict[str, Any]]:
        params = {
            "action": "query", "prop": "langlinks", "titles": title, "lllimit": max(1, int(limit)),
            "format": "json", "redirects": 1,
        }
        url = self._url("/w/api.php")
        try:
            with self._client() as c:
                r = c.get(url, params=params)
        except Exception as exc:
            raise RuntimeError(f"wikipedia langlinks failed: {exc}") from exc
        if r.status_code == 404:
            return []
        if r.status_code in {403, 429} or r.status_code >= 500:
            raise RuntimeError(f"wikipedia langlinks HTTP {r.status_code}: {(r.text or '')[:200]}")
        r.raise_for_status()
        data = r.json()
        pages = ((data.get("query") or {}).get("pages") or {})
        out = []
        for _, page in pages.items():
            for ll in (page.get("langlinks") or []):
                out.append({"lang": ll.get("lang"), "title": ll.get("*") or ll.get("title") or ""})
        return out

    # async variants (best-effort; use sync transport when async not provided)
    async def asummary(self, title: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.summary, title)

    async def aextract(self, title: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.extract, title)

    async def asearch(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, limit)

    async def alanglinks(self, title: str, limit: int = 20) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.langlinks, title, limit)

    def search_extracts_bulk(self, query: str, *, limit: int = 50, langlinks: int = 10) -> list[dict[str, Any]]:
        """Fetch many pages in one API request (generator=search + extracts + langlinks)."""
        limit = max(1, min(int(limit), 50))
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "gsrnamespace": 0,
            "prop": "extracts|langlinks|info",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": "max",
            "lllimit": max(1, min(int(langlinks), 20)),
            "inprop": "url",
            "redirects": 1,
            "format": "json",
            "utf8": 1,
        }
        url = self._url("/w/api.php")
        try:
            with self._client() as c:
                r = c.get(url, params=params)
        except Exception as exc:
            raise RuntimeError(f"wikipedia bulk search failed: {exc}") from exc
        if r.status_code == 404:
            return []
        if r.status_code in {403, 429} or r.status_code >= 500:
            raise RuntimeError(f"wikipedia bulk HTTP {r.status_code}: {(r.text or '')[:200]}")
        r.raise_for_status()
        data = r.json()
        pages = ((data.get("query") or {}).get("pages") or {})
        out = []
        for _, page in pages.items():
            if not isinstance(page, dict) or page.get("missing") is not None:
                continue
            title = page.get("title") or ""
            if isinstance(title, list):
                title = title[0] if title else ""
            title = str(title).strip()
            extract = page.get("extract") or ""
            if isinstance(extract, list):
                extract = "\n".join(str(x) for x in extract if x)
            extract = str(extract).strip()
            if not title or not extract:
                continue
            llinks = []
            for ll in (page.get("langlinks") or []):
                ll_lang = str(ll.get("lang") or "").strip().lower()
                raw_ll = ll.get("*") or ll.get("title") or ""
                if isinstance(raw_ll, list):
                    raw_ll = raw_ll[0] if raw_ll else ""
                ll_title = str(raw_ll).strip()
                if ll_lang and ll_title:
                    llinks.append({"lang": ll_lang, "title": ll_title})
            out.append({
                "title": title,
                "extract": extract,
                "url": page.get("fullurl") or page.get("canonicalurl") or f"wikipedia://{self.lang}/{title}",
                "lang": self.lang,
                "pageid": page.get("pageid"),
                "langlinks": llinks,
                "source": "wikipedia_bulk",
            })
        # stable order: larger extracts first
        out.sort(key=lambda d: (-len(d.get("extract") or ""), d.get("title") or ""))
        return out


class CodeExtractor:
    """Extract reusable code patterns/skills from source files."""

    def __init__(self, sandbox: Sandbox | None = None):
        self.sandbox = sandbox or Sandbox()

    @staticmethod
    def _used_imports(tree: ast.Module) -> list[str]:
        lines: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split('.')[0] in _SAFE_PY_IMPORTS:
                        lines.append(f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""))
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or '').split('.')[0]
                if mod in _SAFE_PY_IMPORTS:
                    names = []
                    ok = True
                    for alias in node.names:
                        if alias.name == '*':
                            ok = False
                            break
                        names.append(alias.name + (f" as {alias.asname}" if alias.asname else ""))
                    if ok and names:
                        lines.append(f"from {mod} import {', '.join(names)}")
        # dedupe preserve order
        seen=set(); out=[]
        for l in lines:
            if l not in seen:
                seen.add(l); out.append(l)
        return out

    @staticmethod
    def _func_source(source: str, node: ast.AST) -> str:
        seg = ast.get_source_segment(source, node)
        return seg or ""

    @staticmethod
    def _independence_ok(code: str, func_name: str) -> bool:
        try:
            tree = ast.parse(code)
        except Exception:
            return False
        # collect defined names
        defined = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
        defined.update(_SAFE_PY_IMPORTS)
        defined.update({"True","False","None"})
        # imports and function defs
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(node.name)
                for arg in list(node.args.args) + list(node.args.kwonlyargs) + list(node.args.posonlyargs):
                    defined.add(arg.arg)
                if node.args.vararg: defined.add(node.args.vararg.arg)
                if node.args.kwarg: defined.add(node.args.kwarg.arg)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    defined.add(a.asname or a.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name != '*':
                        defined.add(a.asname or a.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                            defined.add(n.id)
            elif isinstance(node, ast.For):
                for n in ast.walk(node.target):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        defined.add(n.id)
            elif isinstance(node, ast.comprehension):
                for n in ast.walk(node.target):
                    if isinstance(n, ast.Name):
                        defined.add(n.id)
        # undefined name loads at module level? focus on function body names
        func = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                func = node
                break
        if func is None:
            return False
        # allow local names collected broadly; this is a conservative heuristic
        missing = []
        for node in ast.walk(func):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in defined:
                    missing.append(node.id)
        return len(missing) == 0

    def extract_python(self, source: str, *, filename: str = "") -> dict[str, Any]:
        out = {"skills": [], "patterns": [], "errors": []}
        try:
            tree = ast.parse(source)
        except Exception as exc:
            out["errors"].append(str(exc))
            return out
        imports = self._used_imports(tree)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            name = node.name
            if name.startswith('_'):
                # skip private helpers except maybe
                pass
            func_src = self._func_source(source, node)
            if not func_src.strip():
                continue
            # build candidate code with needed imports
            needed = []
            func_names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            for imp in imports:
                # include if imported name appears
                token = imp.split()[-1]
                mod = imp.split()[1].split('.')[0] if imp.startswith('import ') else imp.split()[1]
                # heuristic include
                imported_names = set()
                if imp.startswith('from '):
                    part = imp.split(' import ',1)[1]
                    for piece in part.split(','):
                        piece = piece.strip().split()[-1]
                        if piece:
                            imported_names.add(piece)
                else:
                    imported_names.add(mod)
                if imported_names & func_names:
                    needed.append(imp)
            code = "\n".join(needed + [func_src]).strip() + "\n"
            issues = static_check(code)
            rec: dict[str, Any] = {
                "name": name, "kind": "python_function", "file": filename,
                "static_ok": len(issues) == 0,
            }
            if issues:
                rec["static_issues"] = issues
                out["patterns"].append({**rec, "language": "python", "code": code[:8000]})
                continue
            # independence
            if not self._independence_ok(code, name):
                rec["independence_ok"] = False
                out["patterns"].append({**rec, "language": "python", "code": code[:8000], "reason": "undefined_globals"})
                continue
            rec["independence_ok"] = True
            # runnable with no args?
            run = self.sandbox.run(code, name, [], timeout=2.0)
            rec["run_ok"] = bool(run.get("ok"))
            rec["run_error"] = run.get("error")
            if run.get("ok"):
                rec["code"] = code
                rec["result"] = run.get("result")
                out["skills"].append(rec)
            else:
                out["patterns"].append({**rec, "language": "python", "code": code[:8000], "reason": "not_zero_arg_or_runtime"})
        return out

    @staticmethod
    def extract_js(source: str, *, filename: str = "") -> dict[str, Any]:
        patterns = []
        flags = [p for p in _JS_DANGEROUS if p in source]
        # function declarations
        for m in re.finditer(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*\{", source):
            name = m.group(1)
            body = _extract_brace_block(source, m.end() - 1)
            code = source[m.start():m.start()+len(m.group(0))+len(body)-1] if body else m.group(0)
            patterns.append({"name": name, "kind": "js_function", "language": "javascript", "file": filename,
                             "code": code[:8000], "danger_flags": [f for f in flags if f in code]})
        # arrow / function expressions
        for m in re.finditer(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\s*\(([^)]*)\)|\(([^)]*)\)\s*=>|\s*([A-Za-z_$][\w$]*)\s*=>)", source):
            name = m.group(1)
            # grab to semicolon or brace block
            start = m.start()
            # find brace block
            brace = source.find('{', m.end()-1)
            if brace != -1 and brace < m.end() + 5:
                body = _extract_brace_block(source, brace)
                code = source[start:brace+len(body)]
            else:
                end = source.find(';', m.end())
                code = source[start:end+1 if end!=-1 else min(len(source), start+400)]
            patterns.append({"name": name, "kind": "js_function", "language": "javascript", "file": filename,
                             "code": code[:8000], "danger_flags": [f for f in flags if f in code]})
        return {"skills": [], "patterns": patterns, "errors": [], "danger_flags": flags}

    @staticmethod
    def extract_html(source: str, *, filename: str = "") -> dict[str, Any]:
        patterns = []
        # scripts
        for i, m in enumerate(re.finditer(r"<script\b([^>]*)>([\s\S]*?)</script>", source, re.I), 1):
            attrs = m.group(1) or ""
            body = (m.group(2) or "").strip()
            if not body:
                continue
            name = f"script_{i}"
            src_m = re.search(r"src\s*=\s*['\"]([^'\"]+)['\"]", attrs, re.I)
            rec = {"name": name, "kind": "html_script", "language": "html", "file": filename,
                   "code": body[:8000], "src": src_m.group(1) if src_m else ""}
            patterns.append(rec)
        # forms/ids
        ids = re.findall(r"\bid\s*=\s*['\"]([^'\"]+)['\"]", source, re.I)
        forms = re.findall(r"<form\b([^>]*)>", source, re.I)
        handlers = re.findall(r"\bon[a-z]+\s*=\s*['\"]", source, re.I)
        patterns.append({"name": "html_structure", "kind": "html_structure", "language": "html", "file": filename,
                         "code": f"ids={ids[:50]} forms={len(forms)} inline_handlers={len(handlers)}",
                         "ids": ids[:100], "forms": len(forms), "inline_handlers": len(handlers)})
        return {"skills": [], "patterns": patterns, "errors": [], "danger_flags": ["inline_handler"] if handlers else []}

    @staticmethod
    def extract_sql(source: str, *, filename: str = "") -> dict[str, Any]:
        patterns = []
        # split by semicolon
        stmts = [s.strip() for s in re.split(r";\s*", source) if s.strip()]
        for i, stmt in enumerate(stmts, 1):
            kind = stmt.split(None, 1)[0].lower() if stmt.split() else "sql"
            flags = []
            if _SQL_DANGEROUS_RE.search(stmt):
                flags.append("destructive")
            if re.search(r"\b(select|insert|update|delete)\b.*\bfrom\b.*\+", stmt, re.I) or re.search(r"f['\"]", stmt):
                flags.append("possible_injection_pattern")
            patterns.append({"name": f"sql_{i}_{kind}", "kind": "sql_statement", "language": "sql", "file": filename,
                             "code": stmt[:8000], "danger_flags": flags})
        return {"skills": [], "patterns": patterns, "errors": []}

    def extract_file(self, path: str | Path, content: str | None = None) -> dict[str, Any]:
        p = Path(path)
        suffix = p.suffix.lower()
        text = content if content is not None else p.read_text(encoding="utf-8", errors="replace")
        if suffix == ".py":
            return self.extract_python(text, filename=str(p.name))
        if suffix in {".js", ".mjs", ".cjs", ".ts"}:
            return self.extract_js(text, filename=str(p.name))
        if suffix in {".html", ".htm"}:
            return self.extract_html(text, filename=str(p.name))
        if suffix == ".sql":
            return self.extract_sql(text, filename=str(p.name))
        # unknown: store as generic pattern
        return {"skills": [], "patterns": [{"name": p.stem[:60] or "file", "kind": "code_pattern", "language": suffix.lstrip('.') or "text", "file": str(p.name), "code": text[:8000]}], "errors": []}


def _extract_brace_block(source: str, brace_pos: int) -> str:
    # brace_pos points to '{'
    if brace_pos >= len(source) or source[brace_pos] != '{':
        return ""
    depth = 0
    i = brace_pos
    in_str = None
    esc = False
    while i < len(source):
        ch = source[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'", ''):
            in_str = ch
            i += 1
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return source[brace_pos:i+1]
        i += 1
    return source[brace_pos:]


class UniversalDevourer(SwarmDevourer):
    """SwarmDevourer extended with Wikipedia, repo ingestion and auto-learn."""

    def __init__(self, *args, transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.transport = transport
        self.code = CodeExtractor()

    # ------------------------------------------------------------------ wikipedia
    def devour_wikipedia(self, titles: Iterable[str] = (), *, lang: str = "en", topics: Iterable[str] = (),
                         include_langlinks: bool = True, on_document: Callable[[dict[str, Any]], None] | None = None,
                         learn: bool = True, max_titles: int = 12, base_url: str | None = None) -> dict[str, Any]:
        client = WikipediaClient(lang=lang, base_url=base_url, transport=self.transport, user_agent=self.user_agent)
        report: dict[str, Any] = {
            "kind": "wikipedia", "lang": lang, "titles": [], "fetched": 0, "skipped": 0,
            "langlinks": [], "documents": [], "errors": [], "learned": 0,
        }
        seen: set[str] = set()
        queue: list[tuple[str, str, str | None]] = []  # (lang, title, topic)
        topic_list = [str(t).strip() for t in topics if str(t).strip()]
        title_list = [str(t).strip() for t in titles if str(t).strip()]
        for i, t in enumerate(title_list):
            topic = topic_list[i] if i < len(topic_list) else (topic_list[0] if topic_list else t)
            queue.append((lang, t, topic))
        # also search topics when no titles
        if not queue:
            for topic in topic_list[:max_titles]:
                try:
                    for item in client.search(topic, limit=2):
                        queue.append((lang, item["title"], topic))
                except Exception as exc:
                    report["errors"].append(str(exc))
        while queue and report["fetched"] < max_titles:
            l, title, topic = queue.pop(0)
            key = f"{l}|{title.lower()}"
            if key in seen:
                continue
            seen.add(key)
            c = WikipediaClient(lang=l, base_url=base_url, transport=self.transport, user_agent=self.user_agent)
            try:
                page = c.extract(title) or c.summary(title)
            except Exception as exc:
                report["errors"].append(f"{l}:{title}: {exc}")
                continue
            if not page:
                report["skipped"] += 1
                continue
            raw_extract = page.get("extract") or ""
            if isinstance(raw_extract, list):
                raw_extract = "\n".join(str(x) for x in raw_extract if x)
            text = str(raw_extract)
            if not text.strip():
                report["skipped"] += 1
                continue
            raw_title = page.get("title") or title
            if isinstance(raw_title, list):
                raw_title = raw_title[0] if raw_title else title
            page_title = str(raw_title).strip() or str(title)
            raw_url = page.get("url") or f"wikipedia://{l}/{page_title}"
            if isinstance(raw_url, list):
                raw_url = raw_url[0] if raw_url else f"wikipedia://{l}/{page_title}"
            page_url = str(raw_url)
            doc = {
                "url": page_url,
                "final_url": page_url,
                "title": page_title,
                "text": text,
                "source": "wikipedia",
                "lang": str(l),
                "topic": str(topic) if not isinstance(topic, list) else " ".join(str(x) for x in topic),
                "status": 200,
            }
            report["titles"].append(page_title)
            report["fetched"] += 1
            report["documents"].append({"title": doc["title"], "lang": l, "url": doc["url"], "chars": len(text), "topic": doc["topic"]})
            if on_document and learn:
                try:
                    on_document(doc)
                    report["learned"] += 1
                except Exception as exc:
                    report["errors"].append(f"learn:{title}: {exc}")
            # langlinks
            if include_langlinks:
                try:
                    links = c.langlinks(page_title, limit=8)
                except Exception:
                    links = []
                for ll in links:
                    ll_lang = str(ll.get("lang") or "").strip().lower()
                    raw_ll = ll.get("title") or ll.get("*") or ""
                    if isinstance(raw_ll, list):
                        raw_ll = raw_ll[0] if raw_ll else ""
                    ll_title = str(raw_ll).strip()
                    if not ll_lang or not ll_title:
                        continue
                    report["langlinks"].append({"lang": ll_lang, "title": ll_title, "source_title": page_title})
                    if len(queue) < max_titles * 3:
                        k2 = f"{ll_lang}|{ll_title.lower()}"
                        if k2 not in seen:
                            queue.append((ll_lang, ll_title, topic))
        return report


    @staticmethod
    def _text_fingerprint(text: str) -> str:
        norm = normalize_space(text).lower()[:4000]
        return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()

    @staticmethod
    def _clean_text(text: str) -> str:
        # basic boilerplate/HTML stripping for plain-text ingestion
        t = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", text or "")
        t = re.sub(r"(?is)<[^>]+>", " ", t)
        t = html_lib.unescape(t)
        t = normalize_space(t)
        return t

    async def devour_sources_parallel(self, sources: list[dict[str, Any]], *, concurrency: int = 25,
                                      on_document: Callable[[dict[str, Any]], None] | None = None,
                                      learn: bool = True) -> dict[str, Any]:
        """Process many sources concurrently (bounded by semaphore)."""
        sem = asyncio.Semaphore(max(1, int(concurrency)))
        seen_fp: set[str] = set()
        report: dict[str, Any] = {"kind": "parallel_batch", "requested": len(sources), "fetched": 0, "skipped": 0, "errors": [], "documents": []}

        async def handle_one(src: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                kind = str(src.get("kind") or "wikipedia_bulk").lower()
                try:
                    if kind == "wikipedia_bulk":
                        res = await asyncio.to_thread(
                            self.devour_wikipedia_bulk,
                            src.get("topics") or [],
                            languages=src.get("languages"),
                            per_topic=int(src.get("per_topic", 20)),
                            on_document=None,
                            learn=False,
                            base_url=src.get("base_url"),
                        )
                    elif kind == "arxiv_bulk":
                        res = await asyncio.to_thread(
                            self.devour_arxiv_bulk,
                            str(src.get("query") or "machine learning"),
                            max_results=int(src.get("max_results", 50)),
                            on_document=None,
                            learn=False,
                        )
                    elif kind == "crawl":
                        res = await asyncio.to_thread(
                            self.crawl_sync,
                            src.get("seeds") or [],
                            None,
                            src.get("query"),
                            max_pages=int(src.get("max_pages", 3)),
                            follow_links=bool(src.get("follow_links", True)),
                        )
                        # normalize shape
                        docs = []
                        for d in (res.get("documents") or []):
                            if isinstance(d, dict):
                                docs.append(d)
                        res = {"fetched": len(docs), "documents": docs, "errors": res.get("errors") or []}
                    else:
                        res = {"fetched": 0, "documents": [], "errors": [f"unknown source kind: {kind}"]}
                except Exception as exc:
                    res = {"fetched": 0, "documents": [], "errors": [str(exc)]}
                return {"src": src, "res": res}

        results = await asyncio.gather(*(handle_one(s) for s in sources), return_exceptions=True)
        for item in results:
            if isinstance(item, Exception):
                report["errors"].append(str(item))
                continue
            res = item.get("res") or {}
            for err in (res.get("errors") or []):
                report["errors"].append(str(err))
            for doc in (res.get("documents") or []):
                if not isinstance(doc, dict):
                    continue
                text = self._clean_text(str(doc.get("text") or doc.get("extract") or ""))
                if not text or len(text) < 40:
                    report["skipped"] += 1
                    continue
                fp = self._text_fingerprint(text)
                if fp in seen_fp:
                    report["skipped"] += 1
                    continue
                seen_fp.add(fp)
                clean_doc = dict(doc)
                clean_doc["text"] = text
                clean_doc["fingerprint"] = fp
                report["fetched"] += 1
                report["documents"].append({"title": clean_doc.get("title"), "lang": clean_doc.get("lang"), "url": clean_doc.get("url"), "chars": len(text)})
                if on_document and learn:
                    try:
                        on_document(clean_doc)
                    except Exception as exc:
                        report["errors"].append(f"learn:{clean_doc.get('title','')}: {exc}")
                # drop raw text reference ASAP
                clean_doc.pop("text", None)
        return report

    def devour_wikipedia_bulk(self, topics: Iterable[str] = (), *, languages: Iterable[str] | None = None,
                              per_topic: int = 50, on_document: Callable[[dict[str, Any]], None] | None = None,
                              learn: bool = True, base_url: str | None = None) -> dict[str, Any]:
        """Bulk-ingest Wikipedia via one search+extracts request per topic/language.

        This is much faster than per-title fetches (bounded; no external LLM).
        """
        langs = [str(x).strip().lower() for x in (languages or ["en", "ar", "zh", "fr", "de", "es", "ru"]) if str(x).strip()]
        if not langs:
            langs = ["en"]
        topic_list = [str(t).strip() for t in topics if str(t).strip()]
        report: dict[str, Any] = {
            "kind": "wikipedia_bulk", "languages": langs, "topics": topic_list,
            "fetched": 0, "skipped": 0, "errors": [], "documents": [], "langlinks": [],
        }
        seen: set[str] = set()
        for lang in langs:
            client = WikipediaClient(lang=lang, base_url=base_url, transport=self.transport, user_agent=self.user_agent)
            for topic in topic_list:
                try:
                    pages = client.search_extracts_bulk(topic, limit=per_topic, langlinks=10)
                except Exception as exc:
                    report["errors"].append(f"{lang}:{topic}: {exc}")
                    continue
                if not pages:
                    report["skipped"] += 1
                for page in pages:
                    title = str(page.get("title") or "").strip()
                    key = f"{lang}|{title.lower()}"
                    if not title or key in seen:
                        continue
                    seen.add(key)
                    text = str(page.get("extract") or "").strip()
                    if not text:
                        continue
                    doc = {
                        "url": page.get("url") or f"wikipedia://{lang}/{title}",
                        "final_url": page.get("url") or f"wikipedia://{lang}/{title}",
                        "title": title,
                        "text": text,
                        "source": "wikipedia_bulk",
                        "lang": lang,
                        "topic": topic,
                        "status": 200,
                    }
                    report["fetched"] += 1
                    report["documents"].append({"title": title, "lang": lang, "url": doc["url"], "chars": len(text), "topic": topic, "text": text})
                    if on_document and learn:
                        try:
                            on_document(doc)
                        except Exception as exc:
                            report["errors"].append(f"learn:{lang}:{title}: {exc}")
                    for ll in (page.get("langlinks") or [])[:10]:
                        ll_lang = str(ll.get("lang") or "").strip().lower()
                        ll_title = str(ll.get("title") or ll.get("*") or "").strip()
                        if ll_lang and ll_title:
                            report["langlinks"].append({"lang": ll_lang, "title": ll_title, "source_title": title})
        return report

    def devour_arxiv_bulk(self, query: str, *, max_results: int = 150,
                          on_document: Callable[[dict[str, Any]], None] | None = None,
                          learn: bool = True) -> dict[str, Any]:
        """Bulk-ingest arXiv abstracts (single API query)."""
        from .crawler import ArxivSeeder
        report: dict[str, Any] = {"kind": "arxiv_bulk", "query": query, "fetched": 0, "errors": [], "documents": []}
        try:
            seeder = ArxivSeeder(user_agent=self.user_agent, timeout=20.0, max_results=max_results)
            items = seeder.search(query, max_results=max_results)
        except Exception as exc:
            report["errors"].append(str(exc))
            return report
        for item in items:
            title = str(item.get("title") or "").strip()
            summary = str(item.get("summary") or "").strip()
            text = (title + "\n\n" + summary).strip()
            if not text:
                continue
            doc = {
                "title": title,
                "text": text,
                "source": "arxiv",
                "url": item.get("url") or "",
                "final_url": item.get("url") or "",
                "lang": "en",
                "topic": query,
            }
            report["fetched"] += 1
            report["documents"].append({"title": title, "url": doc["url"], "chars": len(text), "text": text, "lang": "en", "source": "arxiv"})
            if on_document and learn:
                try:
                    on_document(doc)
                except Exception as exc:
                    report["errors"].append(f"learn:{title}: {exc}")
        return report
    # ------------------------------------------------------------------ repo ingestion
    def _iter_local_files(self, root: Path, *, max_files: int = 200) -> Iterable[Path]:
        exts = {".py", ".js", ".mjs", ".cjs", ".ts", ".html", ".htm", ".sql", ".txt", ".md", ".json"}
        skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", "omega_data", "dist", "build"}
        count = 0
        if root.is_file():
            yield root
            return
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith('.')]
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix.lower() not in exts:
                    continue
                yield p
                count += 1
                if count >= max_files:
                    return

    def _fetch_github_repo_files(self, url: str, *, max_files: int = 200, max_file_bytes: int = 200_000) -> list[dict[str, Any]]:
        parts = _github_parts(url)
        if not parts:
            return []
        owner, repo, ref = parts["owner"], parts["repo"], parts["ref"]
        api = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{quote(ref, safe='')}?recursive=1"
        headers = {"User-Agent": self.user_agent, "Accept": "application/vnd.github+json"}
        files: list[dict[str, Any]] = []
        try:
            with httpx.Client(timeout=20.0, headers=headers, transport=self.transport, follow_redirects=True) as c:
                r = c.get(api)
                if r.status_code != 200:
                    return files
                data = r.json()
                tree = data.get("tree") or []
                exts = {".py", ".js", ".mjs", ".cjs", ".ts", ".html", ".htm", ".sql", ".md", ".json"}
                for item in tree:
                    if item.get("type") != "blob":
                        continue
                    path = str(item.get("path") or "")
                    suffix = Path(path).suffix.lower()
                    if suffix not in exts:
                        continue
                    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
                    rr = c.get(raw_url)
                    if rr.status_code != 200:
                        continue
                    content = rr.text[:max_file_bytes]
                    files.append({"path": path, "name": Path(path).name, "content": content})
                    if len(files) >= max_files:
                        break
        except Exception:
            return files
        return files

    def ingest_repo(self, source: str | Path, *, max_files: int = 200, max_file_bytes: int = 200_000,
                    skills: Any = None, hg: Any = None, hebbian: Any = None,
                    on_document: Callable[[dict[str, Any]], None] | None = None,
                    language: Any = None, extract_patterns: bool = True) -> dict[str, Any]:
        """Ingest a local folder/file or GitHub repo URL into skills/patterns/memory."""
        t0 = time.perf_counter()
        report: dict[str, Any] = {
            "kind": "repo", "source": str(source), "files_scanned": 0, "python_functions": 0,
            "skills_installed": 0, "patterns_recorded": 0, "documents": 0, "errors": [], "files": [],
        }
        src = str(source)
        local = Path(src)
        file_items: list[dict[str, Any]] = []
        if local.exists():
            for fp in self._iter_local_files(local, max_files=max_files):
                try:
                    text = fp.read_text(encoding="utf-8", errors="replace")[:max_file_bytes]
                except Exception as exc:
                    report["errors"].append(f"read:{fp}: {exc}")
                    continue
                file_items.append({"path": str(fp), "name": fp.name, "content": text})
        else:
            file_items = self._fetch_github_repo_files(src, max_files=max_files, max_file_bytes=max_file_bytes)
            if not file_items:
                report["errors"].append("no files loaded (unsupported source or fetch failed)")
        for item in file_items:
            report["files_scanned"] += 1
            path = item["path"]
            name = item["name"]
            text = item["content"]
            suffix = Path(name).suffix.lower()
            if extract_patterns and suffix in {".py", ".js", ".mjs", ".cjs", ".ts", ".html", ".htm", ".sql"}:
                try:
                    extracted = self.code.extract_file(name, content=text)
                except Exception as exc:
                    report["errors"].append(f"extract:{name}: {exc}")
                    extracted = {"skills": [], "patterns": [], "errors": [str(exc)]}
                report["python_functions"] += sum(1 for ptn in extracted.get("skills", []) + extracted.get("patterns", []) if ptn.get("language") == "python")
                # install runnable zero-arg Python skills
                for sk in extracted.get("skills", []):
                    if skills is None:
                        continue
                    code = sk.get("code")
                    if not code:
                        continue
                    try:
                        issues = static_check(code)
                        if issues:
                            continue
                        rec = skills.install(sk["name"], code, metadata={"description": f"Devoured from {name}", "source_file": name, "kind": "devoured"})
                        report["skills_installed"] += 1
                        if hg is not None:
                            nid = hg.add_node("code_pattern", sk["name"], data={"language": "python", "file": name, "kind": "installed_skill", "skill": rec.get("name")}, node_id="cp_" + sha256_hex(code)[:16], merge=True)
                    except Exception as exc:
                        report["errors"].append(f"skill:{name}:{sk.get('name')}: {exc}")
                # record patterns
                for ptn in extracted.get("patterns", []):
                    if hg is None:
                        continue
                    code = str(ptn.get("code") or "")
                    nid = "cp_" + sha256_hex((name + "|" + str(ptn.get("name")) + "|" + code)[:4000])[:16]
                    data = {k: v for k, v in ptn.items() if k != "code"}
                    data["code"] = code[:4000]
                    try:
                        hg.add_node("code_pattern", str(ptn.get("name") or name), data=data, node_id=nid, merge=True)
                        report["patterns_recorded"] += 1
                    except Exception as exc:
                        report["errors"].append(f"pattern:{name}: {exc}")
            # also learn docs for .md/.txt/.json/.html/.sql as text
            if suffix in {".md", ".txt", ".json", ".html", ".htm", ".sql", ".js", ".mjs", ".cjs", ".ts", ".py"}:
                doc = {"url": f"file://{path}", "final_url": f"file://{path}", "title": name, "text": text[:12000], "source": "repo", "status": 200}
                report["documents"] += 1
                if on_document:
                    try:
                        on_document(doc)
                    except Exception:
                        pass
                elif hg is not None:
                    # lightweight direct record
                    try:
                        hg.add_document(title=name, text=text[:12000], source="repo", url=f"file://{path}")
                    except Exception:
                        pass
                if hebbian is not None:
                    try:
                        hebbian.observe(text[:6000])
                    except Exception:
                        pass
                if language is not None:
                    try:
                        language.observe_document(text[:12000], title=name, doc_id=f"repo:{name}")
                    except Exception:
                        pass
            report["files"].append({"name": name, "path": path, "bytes": len(text)})
        report["elapsed_s"] = round(time.perf_counter() - t0, 4)
        return report

    # ------------------------------------------------------------------ auto-learn
    def auto_learn(self, *, topics: Iterable[str] | None = None, languages: Iterable[str] | None = None,
                   max_runs: int = 1, pages_per_run: int = 2, include_langlinks: bool = True,
                   wiki_base_url: str | None = None,
                   on_document: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        langs = [str(x).strip().lower() for x in (languages or ["en", "ar"]) if str(x).strip()]
        if not langs:
            langs = ["en"]
        topic_q: deque[tuple[str, str]] = deque()
        base_topics = list(topics) if topics else ["water", "photosynthesis", "memory", "energy", "algorithm"]
        for t in base_topics:
            topic_q.append((str(t), langs[0]))
        report: dict[str, Any] = {"kind": "auto_learn", "runs": [], "languages_seen": list(langs), "topics_seen": [], "errors": []}
        runs = 0
        seen_topics: set[str] = set()
        while topic_q and runs < max(1, int(max_runs)):
            topic, lang = topic_q.popleft()
            norm_topic = topic.strip().lower()
            if not topic or norm_topic in seen_topics:
                continue
            seen_topics.add(norm_topic)
            report["topics_seen"].append(topic)
            run = {"run": runs + 1, "topic": topic, "lang": lang, "wikipedia": None, "discovered_topics": [], "discovered_languages": []}
            try:
                wiki = self.devour_wikipedia(topics=[topic], lang=lang, include_langlinks=include_langlinks,
                                             on_document=on_document, learn=True, max_titles=max(1, int(pages_per_run)),
                                             base_url=wiki_base_url)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                wiki = {"error": err, "errors": [err], "fetched": 0, "documents": [], "langlinks": []}
                report["errors"].append({"topic": topic, "lang": lang, "error": err})
            run["wikipedia"] = wiki
            for err in (wiki.get("errors") or []) if isinstance(wiki, dict) else []:
                report["errors"].append({"topic": topic, "lang": lang, "error": str(err)})
            # discover new topics from keywords of fetched docs
            for doc in (wiki.get("documents") or []) if isinstance(wiki, dict) else []:
                title = str(doc.get("title") or "")
                for tok in content_tokens(title)[:4]:
                    if tok not in seen_topics and len(tok) > 2:
                        run["discovered_topics"].append(tok)
                        if len(topic_q) < 50:
                            topic_q.append((tok, lang))
            # discover languages
            for ll in (wiki.get("langlinks") or []) if isinstance(wiki, dict) else []:
                ll_lang = str(ll.get("lang") or "").strip().lower()
                ll_title = str(ll.get("title") or "").strip()
                if ll_lang and ll_lang not in report["languages_seen"]:
                    report["languages_seen"].append(ll_lang)
                    run["discovered_languages"].append(ll_lang)
                if ll_lang and ll_title and len(topic_q) < 50:
                    topic_q.append((ll_title, ll_lang))
            report["runs"].append(run)
            runs += 1
        report["runs_count"] = runs
        return report

    async def aauto_learn(self, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.auto_learn, **kwargs)
