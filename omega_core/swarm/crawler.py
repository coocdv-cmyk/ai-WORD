"""Autonomous, robots-aware web swarm and arXiv seeder.

The swarm is intentionally conservative: it fetches only public HTTP(S) pages
whose robots.txt policy (RFC-9309 style, longest-match) permits the configured
user agent, enforces per-domain politeness delays, caps pages/depth/time/bytes
and never downloads binary payloads.  When its frontier empties it can seed
itself with a bounded number of arXiv queries derived from the keywords of the
documents it has just read.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
import time
import xml.etree.ElementTree as ET
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit

import httpx

from ..config import CRAWL_MAX_BYTES, CRAWL_TIMEOUT, CRAWL_USER_AGENT
from ..memory.text import STOPWORDS, tokenize
from ..utils import atomic_write_text, normalize_ws, save_json, sha256_hex, utc_now
from .extract_web import (
    RobotsPolicy,
    canonicalize_url,
    extract_content,
    is_binary_url,
    parse_robots,
)

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"
ACCEPT_HEADER = "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5"
MIN_TEXT_CHARS = 40
MAX_REDIRECTS = 4

_BINARY_CTYPES = (
    "image/", "audio/", "video/", "font/", "application/pdf", "application/zip",
    "application/octet-stream", "application/x-gzip", "application/x-tar", "application/msword",
    "application/vnd.", "application/x-msdownload", "application/wasm",
)
_ARXIV_FIELD_RE = re.compile(r"\b(?:all|ti|ab|au|cat|abs|co|jr|rn|id):", re.IGNORECASE)


def _normalize_query(query: str) -> str:
    q = normalize_ws(query or "")
    if not q:
        return "cat:cs.AI"
    if _ARXIV_FIELD_RE.search(q):
        return q
    # Multi-word free text becomes an explicit AND over all-fields.
    terms = [t for t in re.split(r"\s+", q) if t]
    return " AND ".join(f"all:{t}" for t in terms[:8])


def _is_binary_ctype(content_type: str) -> bool:
    ct = (content_type or "").lower()
    return any(ct.startswith(prefix) for prefix in _BINARY_CTYPES)


def _valid_url(url: str) -> bool:
    return bool(canonicalize_url(url))


class ArxivSeeder:
    """Query the public arXiv Atom API for seed documents (no key required)."""

    def __init__(self, user_agent: str = CRAWL_USER_AGENT, timeout: float = CRAWL_TIMEOUT,
                 max_results: int = 5, client: httpx.Client | None = None):
        self.user_agent = user_agent
        self.timeout = float(timeout)
        self.max_results = int(max_results)
        self._client = client

    @staticmethod
    def parse_feed(xml_text: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Parse an arXiv Atom feed into seed records."""
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []
        out: list[dict[str, Any]] = []
        for entry in root.findall(f"{ATOM_NS}entry"):
            raw_id = normalize_ws(entry.findtext(f"{ATOM_NS}id") or "")
            title = normalize_ws(entry.findtext(f"{ATOM_NS}title") or "")
            summary = normalize_ws(entry.findtext(f"{ATOM_NS}summary") or "")
            published = normalize_ws(entry.findtext(f"{ATOM_NS}published") or "")
            authors = [
                normalize_ws(a.findtext(f"{ATOM_NS}name") or "")
                for a in entry.findall(f"{ATOM_NS}author")
            ]
            if not raw_id or not title:
                continue
            abs_url = raw_id.replace("http://", "https://", 1)
            if not _valid_url(abs_url):
                continue
            out.append({
                "id": raw_id,
                "url": abs_url,
                "title": title,
                "summary": summary,
                "published": published,
                "authors": [a for a in authors if a],
                "source": "arxiv",
            })
            if len(out) >= int(max_results):
                break
        return out

    def _params(self, query: str, max_results: int, sort_by: str) -> dict[str, Any]:
        return {
            "search_query": _normalize_query(query),
            "start": 0,
            "max_results": max(1, min(int(max_results), 20)),
            "sortBy": sort_by if sort_by in ("relevance", "lastUpdatedDate", "submittedDate") else "relevance",
            "sortOrder": "descending",
        }

    def search(self, query: str, max_results: int | None = None, sort_by: str = "relevance") -> list[dict[str, Any]]:
        limit = self.max_results if max_results is None else int(max_results)
        headers = {"User-Agent": self.user_agent, "Accept": "application/atom+xml, application/xml;q=0.9"}
        params = self._params(query, limit, sort_by)
        try:
            if self._client is not None:
                resp = self._client.get(ARXIV_API, params=params, headers=headers, timeout=self.timeout)
            else:
                with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                    resp = client.get(ARXIV_API, params=params, headers=headers)
            resp.raise_for_status()
        except Exception as exc:  # network errors are reported to the caller, not raised as crashes
            raise RuntimeError(f"arXiv query failed: {type(exc).__name__}: {exc}") from exc
        return self.parse_feed(resp.text, max_results=limit)

    async def asearch(self, query: str, max_results: int | None = None, *,
                      client: httpx.AsyncClient | None = None, sort_by: str = "relevance") -> list[dict[str, Any]]:
        limit = self.max_results if max_results is None else int(max_results)
        headers = {"User-Agent": self.user_agent, "Accept": "application/atom+xml, application/xml;q=0.9"}
        params = self._params(query, limit, sort_by)
        own = client is None
        if own:
            client = httpx.AsyncClient(timeout=self.timeout, follow_redirects=True)
        try:
            try:
                resp = await client.get(ARXIV_API, params=params, headers=headers)
                resp.raise_for_status()
            except Exception as exc:
                raise RuntimeError(f"arXiv query failed: {type(exc).__name__}: {exc}") from exc
            return self.parse_feed(resp.text, max_results=limit)
        finally:
            if own and client is not None:
                await client.aclose()


def _same_site(host_a: str, host_b: str) -> bool:
    a = host_a.lower().removeprefix("www.")
    b = host_b.lower().removeprefix("www.")
    return a == b or a.endswith("." + b) or b.endswith("." + a)


def _classify_skipped(report_skipped: list[dict[str, Any]], info: dict[str, Any]) -> None:
    item: dict[str, Any] = {"url": info.get("url", ""), "reason": info.get("reason", "unknown")}
    for key in ("status", "content_type"):
        if info.get(key) is not None:
            item[key] = info[key]
    if len(report_skipped) < 200:
        report_skipped.append(item)


class SwarmDevourer:
    """Polite asynchronous crawler with keyword-driven arXiv self-seeding."""

    def __init__(self, cache_dir: str | Path | None = None, user_agent: str = CRAWL_USER_AGENT,
                 max_pages: int = 8, max_depth: int = 1, time_budget: float = 30.0,
                 max_bytes: int = CRAWL_MAX_BYTES, max_total_bytes: int = 8_000_000,
                 timeout: float = CRAWL_TIMEOUT, default_delay: float = 1.0, max_delay: float = 5.0,
                 max_links_per_page: int = 30, max_queue: int = 240, same_domain_only: bool = False,
                 follow_links: bool = True, allow_private: bool = False, self_seed: bool = True,
                 max_self_seeds: int = 2, max_seeds_per_query: int = 3,
                 seeder: ArxivSeeder | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.user_agent = user_agent
        self.max_pages = max(1, int(max_pages))
        self.max_depth = max(0, int(max_depth))
        self.time_budget = max(0.1, float(time_budget))
        self.max_bytes = max(1_000, int(max_bytes))
        self.max_total_bytes = max(1_000, int(max_total_bytes))
        self.timeout = float(timeout)
        self.default_delay = max(0.0, float(default_delay))
        self.max_delay = max(0.0, float(max_delay))
        self.max_links_per_page = max(0, int(max_links_per_page))
        self.max_queue = max(1, int(max_queue))
        self.same_domain_only = bool(same_domain_only)
        self.follow_links = bool(follow_links)
        self.allow_private = bool(allow_private)
        self.self_seed = bool(self_seed)
        self.max_self_seeds = max(0, int(max_self_seeds))
        self.max_seeds_per_query = max(1, int(max_seeds_per_query))
        self.seeder = seeder or ArxivSeeder(user_agent=user_agent, timeout=timeout)
        self.transport = transport
        self._robots: dict[str, RobotsPolicy] = {}
        self._robots_error: dict[str, str] = {}
        self._last_access: dict[str, float] = {}

    # ------------------------------------------------------------------ safety / politeness
    async def _host_is_public(self, host: str) -> bool:
        if self.allow_private:
            return True
        host = (host or "").strip().lower().rstrip(".")
        if not host:
            return False
        try:
            ip = ipaddress.ip_address(host)
            return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                        or ip.is_multicast or ip.is_unspecified)
        except ValueError:
            pass
        try:
            loop = asyncio.get_running_loop()
            infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except Exception:
            return False
        if not infos:
            return False
        for info in infos:
            try:
                ip = ipaddress.ip_address(info[4][0])
            except ValueError:
                return False
            if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                    or ip.is_multicast or ip.is_unspecified):
                return False
        return True

    async def _wait_turn(self, host: str, delay: float) -> None:
        if delay <= 0:
            self._last_access[host] = time.monotonic()
            return
        last = self._last_access.get(host)
        now = time.monotonic()
        if last is not None:
            wait = delay - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
        self._last_access[host] = time.monotonic()

    async def _robots_for(self, client: httpx.AsyncClient, url: str, state: dict[str, Any]) -> RobotsPolicy:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        cached = self._robots.get(origin)
        if cached is not None:
            return cached
        host = parts.hostname or ""
        policy = RobotsPolicy(rules=[], crawl_delay=0.0)
        robots_url = origin + "/robots.txt"
        await self._wait_turn(host, min(self.default_delay, self.max_delay))
        state["robots_fetched"] += 1
        try:
            resp = await client.get(robots_url, headers={
                "User-Agent": self.user_agent, "Accept": "text/plain,*/*;q=0.5",
            })
            status = resp.status_code
            if status == 200 and len(resp.content) <= 500_000:
                policy = parse_robots(resp.text, user_agent=self.user_agent)
            elif status in (401, 403) or status >= 500:
                policy = RobotsPolicy(rules=[])
                policy.disallow_all = True
                self._robots_error[origin] = f"robots.txt returned HTTP {status}"
            else:
                # 404/410/other 4xx/3xx: no restrictions published.
                policy = RobotsPolicy(rules=[], crawl_delay=0.0)
        except Exception as exc:
            policy = RobotsPolicy(rules=[])
            policy.disallow_all = True
            self._robots_error[origin] = f"robots.txt unavailable: {type(exc).__name__}"
            state["errors"].append({"stage": "robots", "url": robots_url, "error": self._robots_error[origin]})
        self._robots[origin] = policy
        return policy

    # ------------------------------------------------------------------ fetching
    async def _fetch(self, client: httpx.AsyncClient, url: str, state: dict[str, Any]) -> dict[str, Any]:
        current = canonicalize_url(url)
        for _hop in range(MAX_REDIRECTS + 1):
            if not current:
                return {"ok": False, "url": url, "reason": "invalid_url"}
            parts = urlsplit(current)
            host = parts.hostname or ""
            if not await self._host_is_public(host):
                return {"ok": False, "url": current, "reason": "non_public_host"}
            policy = await self._robots_for(client, current, state)
            if not policy.allowed(current, self.user_agent):
                origin = f"{parts.scheme}://{parts.netloc}"
                reason = "robots_unavailable" if origin in self._robots_error else "robots_disallowed"
                info = {"ok": False, "url": current, "reason": reason}
                if origin in self._robots_error:
                    info["detail"] = self._robots_error[origin]
                return info
            delay = policy.crawl_delay if policy.crawl_delay > 0 else self.default_delay
            await self._wait_turn(host, min(max(delay, 0.0), self.max_delay))
            try:
                async with client.stream("GET", current, headers={
                    "User-Agent": self.user_agent, "Accept": ACCEPT_HEADER,
                }) as resp:
                    status = resp.status_code
                    if status in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        nxt = canonicalize_url(location, current) if location else None
                        if not nxt:
                            return {"ok": False, "url": current, "reason": "bad_redirect", "status": status}
                        current = nxt
                        continue
                    if status != 200:
                        return {"ok": False, "url": current, "reason": f"http_{status}", "status": status}
                    ctype = resp.headers.get("content-type", "")
                    if _is_binary_ctype(ctype) or is_binary_url(current):
                        return {"ok": False, "url": current, "reason": "binary_content",
                                "status": status, "content_type": ctype}
                    chunks: list[bytes] = []
                    received = 0
                    truncated = False
                    async for chunk in resp.aiter_bytes():
                        if not chunk:
                            continue
                        remaining = self.max_bytes - received
                        if remaining <= 0:
                            truncated = True
                            break
                        if len(chunk) > remaining:
                            chunks.append(chunk[:remaining])
                            received += remaining
                            truncated = True
                            break
                        chunks.append(chunk)
                        received += len(chunk)
                    body = b"".join(chunks)
            except httpx.TimeoutException:
                return {"ok": False, "url": current, "reason": "timeout"}
            except httpx.HTTPError as exc:
                return {"ok": False, "url": current, "reason": f"http_error: {type(exc).__name__}: {exc}"}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "url": current, "reason": f"fetch_error: {type(exc).__name__}: {exc}"}
            if truncated:
                state["truncated_pages"] += 1
            extracted = extract_content(body, ctype, url=current)
            kind = extracted.get("kind", "unsupported")
            text = (extracted.get("text") or "").strip()
            if kind in ("binary", "unsupported"):
                return {"ok": False, "url": current, "reason": f"unsupported_content:{kind}",
                        "status": 200, "content_type": ctype}
            if len(text) < MIN_TEXT_CHARS:
                return {"ok": False, "url": current, "reason": "too_little_text", "status": 200}
            title = normalize_ws(extracted.get("title") or "")
            if not title:
                first_line = text.splitlines()[0] if text else current
                title = normalize_ws(first_line)[:100] or current
            return {
                "ok": True,
                "url": current,
                "final_url": current,
                "status": 200,
                "content_type": ctype,
                "truncated": truncated,
                "title": title[:300],
                "text": text,
                "links": list(extracted.get("links") or [])[:200],
                "bytes": received,
                "kind": kind,
            }
        return {"ok": False, "url": current or url, "reason": "too_many_redirects"}

    # ------------------------------------------------------------------ self-seeding
    async def _self_seed_once(self, queue: deque[tuple[str, int, str]], enqueued: set[str],
                              keywords: Counter[str], pending_queries: list[str],
                              state: dict[str, Any]) -> bool:
        """Try one bounded arXiv self-seed query. Returns True if work was queued."""
        query: str | None = None
        if pending_queries:
            query = pending_queries.pop(0)
        elif keywords:
            top = [w for w, _ in keywords.most_common(3) if len(w) >= 3]
            if top:
                query = " ".join(top[:3])
        if not query:
            return False
        state["self_seeds_attempted"] += 1
        record: dict[str, Any] = {"query": query, "queued": 0}
        try:
            results = await self.seeder.asearch(query, max_results=min(3, self.max_seeds_per_query))
        except Exception as exc:  # noqa: BLE001
            record["error"] = f"{type(exc).__name__}: {exc}"
            state["self_seeds"].append(record)
            return False
        for item in results or []:
            url = item.get("url") if isinstance(item, dict) else str(item)
            if not url:
                continue
            cu = canonicalize_url(url)
            if cu and cu not in enqueued and not is_binary_url(cu) and len(queue) < self.max_queue:
                enqueued.add(cu)
                queue.append((cu, 0, "arxiv_self_seed"))
                record["queued"] += 1
                record.setdefault("urls", []).append(cu)
        state["self_seeds"].append(record)
        return record["queued"] > 0

    # ------------------------------------------------------------------ main loop
    async def crawl(self, seeds: Iterable[str] | None = None,
                    on_document: Callable[[dict[str, Any]], Any] | None = None,
                    query: str | None = None, *,
                    max_pages: int | None = None, max_depth: int | None = None,
                    time_budget: float | None = None, self_seed: bool | None = None,
                    self_seed_queries: list[str] | None = None,
                    same_domain_only: bool | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        page_limit = self.max_pages if max_pages is None else max(1, int(max_pages))
        depth_limit = self.max_depth if max_depth is None else max(0, int(max_depth))
        budget = self.time_budget if time_budget is None else max(0.1, float(time_budget))
        allow_self_seed = self.self_seed if self_seed is None else bool(self_seed)
        same_site_only = self.same_domain_only if same_domain_only is None else bool(same_domain_only)

        state: dict[str, Any] = {
            "skipped": [], "errors": [], "callback_errors": [], "seed_queries": [],
            "self_seeds": [], "self_seeds_attempted": 0, "robots_fetched": 0,
            "truncated_pages": 0, "bytes_fetched": 0,
        }
        fetched: list[dict[str, Any]] = []
        queue: deque[tuple[str, int, str]] = deque()
        enqueued: set[str] = set()
        keywords: Counter[str] = Counter()
        pending_queries: list[str] = [q for q in (self_seed_queries or []) if str(q).strip()]

        def enqueue(url: str, depth: int, source: str) -> str | None:
            cu = canonicalize_url(url)
            if not cu or cu in enqueued or is_binary_url(cu) or len(queue) >= self.max_queue:
                return None
            enqueued.add(cu)
            queue.append((cu, depth, source))
            return cu

        seed_urls: list[str] = []
        for seed in seeds or []:
            if isinstance(seed, dict):
                seed = seed.get("url")
            if seed:
                cu = enqueue(str(seed), 0, "web")
                if cu:
                    seed_urls.append(cu)

        if query:
            state["seed_queries"].append({"query": query, "results": 0, "status": "pending"})
            try:
                results = await self.seeder.asearch(query, max_results=self.max_seeds_per_query)
            except Exception as exc:  # noqa: BLE001
                state["seed_queries"][-1].update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                state["errors"].append({"stage": "seed_query", "query": query, "error": f"{type(exc).__name__}: {exc}"})
            else:
                queued = 0
                for item in results or []:
                    url = item.get("url") if isinstance(item, dict) else str(item)
                    if url:
                        cu = enqueue(url, 0, "arxiv")
                        if cu:
                            queued += 1
                            seed_urls.append(cu)
                state["seed_queries"][-1].update({"results": len(results or []), "queued": queued, "status": "ok"})

        truncated = False
        pages_fetched = 0
        visited_final: set[str] = set()
        self_seed_blocked = not allow_self_seed
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self.timeout),
            "follow_redirects": False,
            "headers": {"User-Agent": self.user_agent},
        }
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            while len(fetched) < page_limit:
                elapsed = time.perf_counter() - t0
                if elapsed >= budget:
                    truncated = True
                    break
                if state["bytes_fetched"] >= self.max_total_bytes:
                    truncated = True
                    break
                if not queue:
                    if (not self_seed_blocked
                            and state["self_seeds_attempted"] < self.max_self_seeds
                            and budget - elapsed > 1.0):
                        queued = await self._self_seed_once(queue, enqueued, keywords, pending_queries, state)
                        if not queued:
                            # Keep trying other pending queries/keywords until attempts are exhausted.
                            if queue or state["self_seeds_attempted"] >= self.max_self_seeds:
                                break
                            if not pending_queries and not keywords:
                                break
                            continue
                    else:
                        break
                url, depth, source = queue.popleft()
                result = await self._fetch(client, url, state)
                if not result.get("ok"):
                    _classify_skipped(state["skipped"], result)
                    continue
                if result["url"] in visited_final:
                    # A redirect resolved to a page we already processed.
                    if len(state["skipped"]) < 200:
                        state["skipped"].append({"url": result["url"], "reason": "duplicate_after_redirect"})
                    continue
                visited_final.add(result["url"])
                pages_fetched += 1
                state["bytes_fetched"] += int(result.get("bytes", 0))
                doc = {
                    "url": result["url"],
                    "title": result["title"],
                    "text": result["text"],
                    "links": result.get("links", []),
                    "kind": result.get("kind", "html"),
                    "source": "arxiv" if source == "arxiv" else "web",
                    "discovered_via": source,
                    "depth": depth,
                    "content_type": result.get("content_type", ""),
                    "bytes": int(result.get("bytes", 0)),
                    "truncated": bool(result.get("truncated", False)),
                    "fetched_at": utc_now(),
                }
                fetched.append({k: doc[k] for k in ("url", "title", "kind", "source", "discovered_via",
                                                     "depth", "bytes", "truncated")} | {"chars": len(doc["text"])})
                # Keyword statistics for self-seeding and link expansion.
                for tok in tokenize(doc["title"] + " " + doc["text"][:20_000]):
                    if len(tok) >= 4 and tok.isalpha() and tok not in STOPWORDS:
                        keywords[tok] += 1
                callback_result = None
                if on_document is not None:
                    try:
                        callback_result = on_document(doc)
                        if asyncio.iscoroutine(callback_result):
                            callback_result = await callback_result
                    except Exception as exc:  # noqa: BLE001
                        state["callback_errors"].append({"url": doc["url"], "error": f"{type(exc).__name__}: {exc}"})
                        callback_result = None
                follow = self.follow_links
                extra_links: list[str] = []
                if isinstance(callback_result, dict):
                    if "follow" in callback_result:
                        follow = bool(callback_result["follow"])
                    for link in callback_result.get("links") or []:
                        if isinstance(link, str):
                            extra_links.append(link)
                    for q in callback_result.get("seed_queries") or []:
                        if isinstance(q, str) and q.strip() and q not in pending_queries:
                            pending_queries.append(q.strip())
                if self.cache_dir is not None:
                    try:
                        doc_dir = self.cache_dir / "docs"
                        doc_dir.mkdir(parents=True, exist_ok=True)
                        atomic_write_text(doc_dir / f"{sha256_hex(doc['url'])[:16]}.json",
                                          json.dumps(doc, ensure_ascii=False))
                    except Exception as exc:  # noqa: BLE001
                        state["errors"].append({"stage": "cache", "url": doc["url"], "error": str(exc)})
                if follow and depth < depth_limit:
                    base_host = urlsplit(doc["url"]).hostname or ""
                    candidates = list(doc["links"]) + extra_links
                    added = 0
                    for link in candidates:
                        if added >= self.max_links_per_page:
                            break
                        cu = canonicalize_url(link, doc["url"])
                        if not cu:
                            continue
                        if same_site_only and not _same_site(urlsplit(cu).hostname or "", base_host):
                            continue
                        if enqueue(cu, depth + 1, "link"):
                            added += 1

        report: dict[str, Any] = {
            "ok": True,
            "pages_fetched": pages_fetched,
            "fetched": fetched,
            "pages_skipped": len(state["skipped"]),
            "skipped": state["skipped"],
            "errors": state["errors"],
            "callback_errors": state["callback_errors"],
            "seed_queries": state["seed_queries"],
            "self_seeds": state["self_seeds"],
            "robots_fetched": state["robots_fetched"],
            "bytes_fetched": state["bytes_fetched"],
            "truncated_pages": state["truncated_pages"],
            "truncated": truncated,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "limits": {
                "max_pages": page_limit,
                "max_depth": depth_limit,
                "time_budget_s": budget,
                "max_bytes_per_page": self.max_bytes,
                "max_total_bytes": self.max_total_bytes,
                "allow_private": self.allow_private,
                "self_seed": allow_self_seed,
            },
            "seeds": seed_urls,
            "queued_remaining": len(queue),
        }
        if self.cache_dir is not None:
            save_json(self.cache_dir / "last_crawl_report.json", report, indent=2)
        return report

    def crawl_sync(self, seeds: Iterable[str] | None = None,
                   on_document: Callable[[dict[str, Any]], Any] | None = None,
                   query: str | None = None, **kwargs: Any) -> dict[str, Any]:
        """Synchronous helper for scripts and tests (not for use inside a running loop)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.crawl(seeds, on_document=on_document, query=query, **kwargs))
        raise RuntimeError("crawl_sync called from a running event loop; await crawl() instead")
