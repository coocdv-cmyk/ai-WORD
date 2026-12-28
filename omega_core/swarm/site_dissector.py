"""Four-layer website dissector (bounded, SSRF-aware, CPU-only).

Layers:
1) Design/UI/UX: colors, fonts, layout/grid/flex, animations, 3D libs.
2) Code/AST: JS/TS/Python/HTML/SQL patterns and reusable skills.
3) API/schema: endpoint paths (/api, /v1, graphql) and JSON-like schema hints.
4) Knowledge: cleaned text distilled into claims/HDC (no raw bloat).
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from ..memory.text import content_tokens, extract_claims, normalize_space
from ..utils import sha256_hex, utc_now
from .universal_devourer import CodeExtractor


DEFAULT_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36 OmegaSingularityBot/1.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en,ar;q=0.9,zh;q=0.8",
}

COLOR_RE = re.compile(r"(?i)(#[0-9a-f]{3,8}\b|rgba?\([^)]+\)|hsla?\([^)]+\))")
FONT_RE = re.compile(r"(?i)font-family\s*:\s*([^;}{]+)")
FONT_FACE_RE = re.compile(r"(?i)@font-face\s*{[^}]*font-family\s*:\s*['\"]?([^;'\"}]+)")
KEYFRAMES_RE = re.compile(r"(?i)@keyframes\s+([a-zA-Z0-9_-]+)")
API_RE = re.compile(r"""(?i)(?:https?://[^\s"'<>]+)?(/(?:api|v\d+)/[a-zA-Z0-9_./?=&%-]*|/graphql\b)""")
JSON_OBJ_RE = re.compile(r"\{[^\{\}]{0,500}\}")
THREE_RE = re.compile(r"(?i)\b(three(?:\.js)?|webgl|webgpu|canvas|getcontext\(['\"]webgl|orbitcontrols|shaderMaterial)\b")
GRID_FLEX_RE = re.compile(r"(?i)\b(display\s*:\s*(?:grid|flex)|grid-template|flex-direction|justify-content|align-items)\b")


class SiteDissector:
    def __init__(self, *, timeout: float = 12.0, max_bytes: int = 1_500_000, max_assets: int = 8,
                 allow_private: bool = False, transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
                 user_agent: str | None = None):
        self.timeout = float(timeout)
        self.max_bytes = int(max_bytes)
        self.max_assets = max(0, int(max_assets))
        self.allow_private = bool(allow_private)
        self.transport = transport
        self.headers = dict(DEFAULT_BROWSER_HEADERS)
        if user_agent:
            self.headers["User-Agent"] = user_agent
        self.code = CodeExtractor()

    async def _host_is_public(self, host: str) -> bool:
        if self.allow_private:
            return True
        host = (host or "").strip().lower().rstrip(".")
        if not host:
            return False
        try:
            ip = ipaddress.ip_address(host)
            return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified)
        except ValueError:
            pass
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except Exception:
            return False
        if not infos:
            return False
        for info in infos:
            try:
                ip = ipaddress.ip_address(info[4][0])
            except ValueError:
                return False
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
                return False
        return True

    async def _fetch_text(self, client: httpx.AsyncClient, url: str) -> dict[str, Any]:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"}:
            return {"ok": False, "url": url, "error": "unsupported_scheme"}
        if not await self._host_is_public(parts.hostname or ""):
            return {"ok": False, "url": url, "error": "blocked_private_host"}
        try:
            r = await client.get(url, headers=self.headers)
        except Exception as exc:
            return {"ok": False, "url": url, "error": str(exc)}
        ct = (r.headers.get("content-type") or "").lower()
        body = r.content[: self.max_bytes]
        text = ""
        try:
            text = body.decode(r.encoding or "utf-8", errors="replace")
        except Exception:
            text = body.decode("utf-8", errors="replace")
        return {"ok": r.status_code < 400, "url": str(r.url), "status": r.status_code, "content_type": ct, "text": text, "bytes": len(body)}

    def _extract_design(self, html_text: str, css_texts: list[str], scripts: list[str]) -> dict[str, Any]:
        combined_css = "\n".join(css_texts)
        colors = []
        seen = set()
        for m in COLOR_RE.findall(html_text + "\n" + combined_css):
            c = normalize_space(m)
            k = c.lower()
            if k in seen:
                continue
            seen.add(k)
            colors.append(c)
            if len(colors) >= 40:
                break
        fonts = []
        for src in (html_text, combined_css):
            for m in FONT_RE.findall(src):
                for part in re.split(r",", m):
                    f = normalize_space(part).strip("'\"")
                    if f and f.lower() not in {x.lower() for x in fonts}:
                        fonts.append(f)
        for m in FONT_FACE_RE.findall(combined_css):
            f = normalize_space(m).strip("'\"")
            if f and f.lower() not in {x.lower() for x in fonts}:
                fonts.append(f)
        layout = []
        for m in GRID_FLEX_RE.findall(html_text + "\n" + combined_css):
            v = normalize_space(m).lower()
            if v not in layout:
                layout.append(v)
        animations = []
        for m in KEYFRAMES_RE.findall(combined_css):
            if m not in animations:
                animations.append(m)
        for m in re.findall(r"(?i)(transition\s*:[^;}{]+|animation\s*:[^;}{]+)", combined_css):
            v = normalize_space(m)
            if v not in animations:
                animations.append(v[:120])
            if len(animations) >= 30:
                break
        libs = []
        blob = html_text + "\n" + "\n".join(scripts)
        for m in THREE_RE.findall(blob):
            v = m.lower()
            if v not in libs:
                libs.append(v)
        if "canvas" in blob.lower() and "canvas" not in libs:
            libs.append("canvas")
        return {
            "colors": colors[:40],
            "fonts": fonts[:20],
            "layout": layout[:30],
            "animations": animations[:30],
            "graphics_3d": libs[:20],
            "has_3d": any(x in libs for x in ("three", "three.js", "webgl", "webgpu", "shaderMaterial")),
        }

    def _extract_api_schema(self, html_text: str, scripts: list[str]) -> dict[str, Any]:
        blob = "\n".join([html_text] + scripts)
        endpoints = []
        seen = set()
        for m in API_RE.findall(blob):
            ep = m.strip()
            if not ep:
                continue
            k = ep.lower()
            if k in seen:
                continue
            seen.add(k)
            endpoints.append(ep[:240])
            if len(endpoints) >= 60:
                break
        schemas = []
        # look for JSON-like object literals with quoted keys
        for m in JSON_OBJ_RE.findall(blob):
            if '"' not in m and "'" not in m:
                continue
            if ":" not in m:
                continue
            compact = normalize_space(m)
            if len(compact) < 8:
                continue
            if compact not in schemas:
                schemas.append(compact[:400])
            if len(schemas) >= 20:
                break
        graphql = [e for e in endpoints if "graphql" in e.lower()] or (["/graphql"] if "graphql" in blob.lower() else [])
        return {"endpoints": endpoints, "graphql": graphql, "json_schemas": schemas}

    def _extract_code(self, url: str, html_text: str, scripts: list[dict[str, Any]], styles: list[dict[str, Any]]) -> dict[str, Any]:
        findings = []
        skills = []
        patterns = []
        # HTML
        h = self.code.extract_html(html_text, filename=url)
        if h.get("ok"):
            patterns.extend(h.get("patterns") or [])
        # scripts
        for item in scripts:
            code = str(item.get("text") or "")
            src = str(item.get("url") or url)
            low = src.lower()
            if low.endswith((".ts", ".tsx")) or "typescript" in low:
                # basic TS/JS pattern capture (no TS compiler dependency)
                patterns.append({"kind": "code_pattern", "language": "typescript", "name": Path(urlsplit(src).path).name or "script.ts", "url": src, "source": "site_dissection"})
                continue
            rec = self.code.extract_js(code, filename=src)
            if rec.get("ok"):
                for p in (rec.get("patterns") or []):
                    p = dict(p)
                    p["url"] = src
                    patterns.append(p)
            # python snippets occasionally embedded
            if "def " in code and "import " in code:
                py = self.code.extract_python(code, filename=src + ".py")
                findings.extend(py.get("findings") or [])
                for sk in (py.get("skills") or []):
                    sk = dict(sk)
                    sk["url"] = src
                    skills.append(sk)
        # inline SQL detection
        for item in scripts:
            code = str(item.get("text") or "")
            if re.search(r"(?i)\b(select|insert|update|create table)\b", code):
                patterns.append({"kind": "code_pattern", "language": "sql", "name": "embedded.sql", "url": item.get("url") or url, "source": "site_dissection"})
        # CSS as design-code pattern
        for item in styles:
            css = str(item.get("text") or "")
            if css.strip():
                patterns.append({"kind": "code_pattern", "language": "css", "name": Path(urlsplit(str(item.get("url") or "style.css")).path).name or "style.css", "url": item.get("url") or url, "source": "site_dissection"})
        return {"patterns": patterns[:60], "skills": skills[:30], "findings": findings[:60]}

    def _distill_knowledge(self, text: str, *, lang_hint: str | None = None) -> dict[str, Any]:
        clean = normalize_space(text)
        # bounded
        if len(clean) > 12000:
            clean = clean[:12000]
        claims = extract_claims(clean, max_claims=24)
        keywords = content_tokens(clean)[:40]
        return {"text": clean, "claims": claims, "keywords": keywords, "lang_hint": lang_hint, "chars": len(clean)}

    async def dissect(self, url: str, *, lang_hint: str | None = None) -> dict[str, Any]:
        url = str(url).strip()
        if not url:
            return {"ok": False, "error": "url is empty"}
        limits = httpx.Limits(max_connections=10, max_keepalive_connections=5)
        timeout = httpx.Timeout(self.timeout)
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, limits=limits, transport=self.transport) as client:
            main = await self._fetch_text(client, url)
            if not main.get("ok"):
                return {"ok": False, "url": url, "error": main.get("error") or f"http_{main.get('status')}"}
            html_text = str(main.get("text") or "")
            base = str(main.get("url") or url)

            # linked assets
            css_links = []
            js_links = []
            for m in re.finditer(r"(?is)<link[^>]+rel=[\"']?stylesheet[\"']?[^>]+href=[\"']([^\"']+)", html_text):
                css_links.append(urljoin(base, m.group(1)))
            for m in re.finditer(r"(?is)<script[^>]+src=[\"']([^\"']+)", html_text):
                js_links.append(urljoin(base, m.group(1)))
            # inline styles/scripts
            inline_css = [normalize_space(m.group(1)) for m in re.finditer(r"(?is)<style[^>]*>(.*?)</style>", html_text)]
            inline_js = [m.group(1) for m in re.finditer(r"(?is)<script(?![^>]+src=)[^>]*>(.*?)</script>", html_text)]

            styles = [{"url": base + "#inline-style", "text": t} for t in inline_css if t]
            scripts = [{"url": base + "#inline-script", "text": t} for t in inline_js if t.strip()]

            for link in css_links[: self.max_assets]:
                res = await self._fetch_text(client, link)
                if res.get("ok") and str(res.get("text") or "").strip():
                    styles.append({"url": res.get("url"), "text": str(res.get("text") or "")})
            for link in js_links[: self.max_assets]:
                res = await self._fetch_text(client, link)
                if res.get("ok") and str(res.get("text") or "").strip():
                    scripts.append({"url": res.get("url"), "text": str(res.get("text") or "")})

        # visible text for knowledge layer
        body_text = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", html_text)
        body_text = re.sub(r"(?is)<[^>]+>", " ", body_text)
        body_text = normalize_space(body_text)

        design = self._extract_design(html_text, [s.get("text", "") for s in styles], [s.get("text", "") for s in scripts])
        code = self._extract_code(base, html_text, scripts, styles)
        api = self._extract_api_schema(html_text, [s.get("text", "") for s in scripts])
        knowledge = self._distill_knowledge(body_text, lang_hint=lang_hint)

        blueprint = {
            "kind": "design_blueprint",
            "url": base,
            "domain": urlsplit(base).netloc,
            "created": utc_now(),
            "design": design,
            "api": {"endpoints": api.get("endpoints", [])[:40], "graphql": api.get("graphql", []), "schema_count": len(api.get("json_schemas") or [])},
            "code": {"patterns": len(code.get("patterns") or []), "skills": len(code.get("skills") or [])},
            "knowledge": {"claims": len(knowledge.get("claims") or []), "chars": knowledge.get("chars", 0)},
            "code_snippets": [p.get("name") for p in (code.get("patterns") or [])[:10]],
            "fingerprint": sha256_hex((base + "|" + str(design.get("colors")[:5]) + "|" + str(api.get("endpoints")[:5])).encode("utf-8", errors="ignore")),
        }
        return {
            "ok": True,
            "url": base,
            "status": main.get("status"),
            "layers": {
                "design": design,
                "code": code,
                "api": api,
                "knowledge": knowledge,
            },
            "blueprint": blueprint,
            "stats": {
                "css_assets": len(styles),
                "js_assets": len(scripts),
                "colors": len(design.get("colors") or []),
                "endpoints": len(api.get("endpoints") or []),
                "claims": len(knowledge.get("claims") or []),
            },
        }

    def dissect_sync(self, url: str, **kwargs: Any) -> dict[str, Any]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.dissect(url, **kwargs))
        raise RuntimeError("dissect_sync called from a running event loop; await dissect() instead")
