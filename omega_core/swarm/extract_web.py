"""Web content extraction, URL canonicalisation and robots.txt policy.

Only public, robots-permitted pages are fetched.  Binary payloads are skipped;
HTML is reduced to clean text plus outbound links, with provenance preserved.
"""

from __future__ import annotations

import json
import re
from html import unescape
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

BINARY_EXTENSIONS = {
    ".pdf", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".exe", ".msi", ".dmg",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".ico", ".mp3", ".mp4", ".wav", ".avi",
    ".mov", ".mkv", ".webm", ".woff", ".woff2", ".ttf", ".eot", ".doc", ".docx", ".xls", ".xlsx",
    ".ppt", ".pptx", ".bin", ".iso", ".class", ".jar", ".pyc", ".onnx", ".pt", ".bin", ".safetensors",
}
TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid",
                   "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "ref", "ref_src", "igshid"}

_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def canonicalize_url(url: str, base: str | None = None) -> str | None:
    try:
        raw = urljoin(base, url.strip()) if base else url.strip()
        parts = urlsplit(raw)
    except Exception:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    host = (parts.hostname or "").lower()
    if not host or "." not in host and host != "localhost":
        return None
    if parts.username or parts.password:
        return None
    port = parts.port
    netloc = host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    path = parts.path or "/"
    # Normalise dot segments.
    segs = []
    for seg in path.split("/"):
        if seg == "..":
            if segs:
                segs.pop()
        elif seg != ".":
            segs.append(seg)
    path = "/".join(segs) or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in TRACKING_PARAMS]
    query.sort()
    q = urlencode(query)
    return urlunsplit((scheme, netloc, path, q, ""))


def is_binary_url(url: str) -> bool:
    try:
        path = urlsplit(url).path.lower()
    except Exception:
        return True
    for ext in BINARY_EXTENSIONS:
        if path.endswith(ext):
            return True
    return False


def _clean_text(text: str) -> str:
    text = unescape(text or "").replace("\xa0", " ").replace("\u200b", "")
    lines = []
    for raw in text.splitlines():
        line = _SPACE_RE.sub(" ", raw).strip()
        if not line:
            lines.append("")
        elif len(line) >= 2:
            lines.append(line)
    merged = "\n".join(lines)
    merged = _MULTI_NL_RE.sub("\n\n", merged)
    return merged.strip()


def extract_html(html: str, url: str = "", max_links: int = 80) -> dict[str, Any]:
    try:
        from bs4 import BeautifulSoup  # type: ignore
        try:
            soup = BeautifulSoup(html, "lxml")
        except Exception:
            soup = BeautifulSoup(html, "html.parser")
    except Exception:
        # Fallback: regex stripping.
        title_m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
        title = _clean_text(re.sub(r"<[^>]+>", " ", title_m.group(1))) if title_m else ""
        links = []
        for m in re.finditer(r'href=["\']([^"\']+)["\']', html, re.IGNORECASE):
            cu = canonicalize_url(m.group(1), url)
            if cu and cu not in links:
                links.append(cu)
        text = _clean_text(re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.IGNORECASE | re.DOTALL))
        text = _clean_text(re.sub(r"<[^>]+>", "\n", text))
        return {"title": title, "text": text, "links": links[:max_links], "kind": "html"}

    title = ""
    if soup.title and soup.title.string:
        title = _clean_text(soup.title.string)
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = _clean_text(h1.get_text(" ", strip=True))
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        cu = canonicalize_url(a.get("href", ""), url)
        if cu and not is_binary_url(cu) and cu not in links:
            links.append(cu)
        if len(links) >= max_links:
            break
    for tag in soup(["script", "style", "noscript", "svg", "canvas", "template", "iframe", "form", "button",
                     "nav", "footer", "header", "aside"]):
        tag.decompose()
    # Prefer semantic main content when present.
    root = soup.find("article") or soup.find("main") or soup.body or soup
    # Wikipedia-specific: keep the content root if present.
    wiki = soup.find(id="mw-content-text")
    if wiki is not None:
        root = wiki
    raw_text = root.get_text("\n", strip=True)
    text = _clean_text(raw_text)
    # Drop very common boilerplate lines.
    boiler = {"jump to content", "main page", "contents", "navigation", "search", "menu", "toggle",
              "personal tools", "namespaces", "views", "more", "print/export", "tools", "languages"}
    filtered_lines = []
    for line in text.splitlines():
        if line.strip().lower() in boiler:
            continue
        if "wikipedia" in line.lower() and len(line) < 80 and ("the free encyclopedia" in line.lower() or "jump to" in line.lower()):
            continue
        filtered_lines.append(line)
    text = _clean_text("\n".join(filtered_lines))
    return {"title": title[:300], "text": text, "links": links, "kind": "html"}


def _strip_tags(xml_text: str) -> str:
    return _clean_text(unescape(re.sub(r"<[^>]+>", " ", xml_text or "")))


def extract_content(body: bytes, content_type: str, url: str = "") -> dict[str, Any]:
    """Decode a fetched payload and return {title, text, links, kind}."""
    ctype = (content_type or "").lower()
    charset = "utf-8"
    m = re.search(r"charset=([\w\-]+)", ctype)
    if m:
        charset = m.group(1)
    if "pdf" in ctype:
        return {"title": "", "text": "", "links": [], "kind": "binary"}
    try:
        raw_text = body.decode(charset, errors="replace")
    except LookupError:
        raw_text = body.decode("utf-8", errors="replace")
    if "html" in ctype or "xhtml" in ctype or raw_text.lstrip()[:200].lower().startswith(("<!doctype html", "<html")):
        result = extract_html(raw_text, url=url)
        result["text"] = result["text"][:250_000]
        return result
    if "json" in ctype or raw_text.lstrip().startswith(("{", "[")):
        try:
            obj = json.loads(raw_text)
        except Exception:
            obj = None
        if isinstance(obj, dict):
            title = str(obj.get("title") or obj.get("name") or "")
            pieces = []
            for key in ("extract", "description", "summary", "content", "text", "abstract", "extract_text"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    pieces.append(_clean_text(val))
            if not pieces:
                pieces = [_clean_text(json.dumps(obj, ensure_ascii=False))[:20_000]]
            return {"title": title[:300], "text": "\n\n".join(pieces)[:250_000], "links": [], "kind": "json"}
    if "xml" in ctype or raw_text.lstrip().startswith("<?xml") or "<rss" in raw_text[:500].lower() or "<feed" in raw_text[:500].lower():
        text = _strip_tags(raw_text)
        title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_text, re.IGNORECASE | re.DOTALL)
        title = _strip_tags(title_m.group(1)) if title_m else ""
        return {"title": title[:300] or "XML document", "text": text[:250_000], "links": [], "kind": "xml"}
    if "text" in ctype or "markdown" in ctype or not ctype:
        return {"title": "", "text": _clean_text(raw_text)[:250_000], "links": [], "kind": "text"}
    return {"title": "", "text": "", "links": [], "kind": "unsupported", "content_type": ctype}


# --------------------------------------------------------------------------- robots.txt
class RobotsPolicy:
    """Minimal RFC-9309-style robots policy with longest-match precedence."""

    def __init__(self, rules: list[dict[str, Any]] | None = None, crawl_delay: float = 0.0):
        self.rules = rules or []   # list of {"allow": bool, "path": str}
        self.crawl_delay = float(crawl_delay or 0.0)
        self.disallow_all = False
        self.allow_all = False

    def allowed(self, url: str, user_agent: str = "*") -> bool:
        if self.disallow_all:
            return False
        if self.allow_all:
            return True
        try:
            parts = urlsplit(url)
            path = parts.path or "/"
            if parts.query:
                path += "?" + parts.query
        except Exception:
            return False
        best_len = -1
        best_allow = True
        for rule in self.rules:
            pat = rule["path"]
            if not pat:
                continue
            if pat.endswith("$"):
                match = path == pat[:-1]
            else:
                match = path.startswith(pat)
            if match:
                plen = len(pat)
                # Longest match wins; allow wins ties.
                if plen > best_len or (plen == best_len and rule["allow"]):
                    best_len = plen
                    best_allow = bool(rule["allow"])
        return best_allow


def parse_robots(text: str, user_agent: str = "OmegaCore") -> RobotsPolicy:
    """Parse robots.txt groups. Supports * and $ wildcards and crawl-delay."""
    groups: list[dict[str, Any]] = []
    current_uas: list[str] = []
    current_rules: list[dict[str, Any]] = []
    current_delay: float | None = None
    last_was_rule = False

    def flush() -> None:
        nonlocal current_uas, current_rules, current_delay, last_was_rule
        if current_uas:
            groups.append({"agents": list(current_uas), "rules": list(current_rules), "delay": current_delay})
        current_uas, current_rules, current_delay, last_was_rule = [], [], None, False

    for raw_line in (text or "").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        field, value = line.split(":", 1)
        field = field.strip().lower()
        value = value.strip()
        if field == "user-agent":
            if last_was_rule:
                flush()
            current_uas.append(value.lower())
            last_was_rule = False
        elif field in ("allow", "disallow"):
            if not current_uas:
                continue
            last_was_rule = True
            if value == "":
                continue
            current_rules.append({"allow": field == "allow", "path": value})
        elif field == "crawl-delay":
            if current_uas:
                last_was_rule = True
                try:
                    current_delay = float(value)
                except ValueError:
                    pass
    flush()
    ua = user_agent.lower()
    ua_token = re.split(r"[/\s]", ua)[0] if ua else "omegacore"
    chosen: dict[str, Any] | None = None
    # Exact token substring match first, then wildcard.
    for group in groups:
        for agent in group["agents"]:
            token = agent.split("/")[0].strip()
            if token and token != "*" and (token in ua_token or ua_token in token):
                chosen = group
                break
        if chosen:
            break
    if chosen is None:
        wildcard_groups = [g for g in groups if "*" in g["agents"]]
        if wildcard_groups:
            # Merge wildcard groups conservatively.
            merged = {"agents": ["*"], "rules": [], "delay": None}
            for g in wildcard_groups:
                merged["rules"].extend(g["rules"])
                if g["delay"] is not None:
                    merged["delay"] = max(merged["delay"] or 0.0, g["delay"])
            chosen = merged
    if chosen is None:
        return RobotsPolicy(rules=[], crawl_delay=0.0)
    return RobotsPolicy(chosen["rules"], chosen["delay"] or 0.0)
