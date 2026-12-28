"""Nightly long-running devourer daemon (bounded, checkpointed, CPU-only)."""
from __future__ import annotations

import random
import time
from typing import Any, Callable

import httpx

from ..utils import dir_size, utc_now
from .crawler import ArxivSeeder, SwarmDevourer
from .universal_devourer import UniversalDevourer


DEFAULT_CURRICULUM: list[dict[str, str]] = [
    {"topic": "software engineering", "lang": "en", "domain": "software"},
    {"topic": "algorithm", "lang": "en", "domain": "algorithms"},
    {"topic": "physics", "lang": "en", "domain": "physics"},
    {"topic": "mathematics", "lang": "en", "domain": "math"},
    {"topic": "accounting", "lang": "en", "domain": "finance"},
    {"topic": "audit", "lang": "en", "domain": "finance"},
    {"topic": "medicine", "lang": "en", "domain": "medicine"},
    {"topic": "Python programming", "lang": "en", "domain": "software"},
    {"topic": "FastAPI web framework", "lang": "en", "domain": "software"},
    {"topic": "web security OWASP", "lang": "en", "domain": "security"},
    {"topic": "database SQL design", "lang": "en", "domain": "software"},
    {"topic": "Rust programming language", "lang": "en", "domain": "software"},
    {"topic": "Go programming language", "lang": "en", "domain": "software"},
    {"topic": "C++ programming", "lang": "en", "domain": "software"},
    {"topic": "JavaScript", "lang": "en", "domain": "software"},
    {"topic": "????? ?????????", "lang": "ar", "domain": "software"},
    {"topic": "?????????", "lang": "ar", "domain": "math"},
    {"topic": "????????", "lang": "ar", "domain": "finance"},
    {"topic": "????", "lang": "ar", "domain": "medicine"},
    {"topic": "????????", "lang": "ar", "domain": "physics"},
    {"topic": "???? ????? ???????", "lang": "ar", "domain": "egyptian"},
    {"topic": "???????? ????????", "lang": "ar", "domain": "egyptian"},
    {"topic": "????", "lang": "zh", "domain": "software"},
    {"topic": "??", "lang": "zh", "domain": "math"},
    {"topic": "Programmation informatique", "lang": "fr", "domain": "software"},
    {"topic": "Programmierung", "lang": "de", "domain": "software"},
]

DEFAULT_REPOS: list[str] = []

FALLBACK_SEEDS = [
    "https://en.wikipedia.org/wiki/Software_engineering",
    "https://en.wikipedia.org/wiki/Algorithm",
    "https://en.wikipedia.org/wiki/Physics",
    "https://en.wikipedia.org/wiki/Mathematics",
    "https://en.wikipedia.org/wiki/Accounting",
    "https://en.wikipedia.org/wiki/Medicine",
    "https://docs.python.org/3/tutorial/index.html",
    "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide",
    "https://developer.mozilla.org/en-US/docs/Web/HTML",
    "https://developer.mozilla.org/en-US/docs/Web/CSS",
    "https://fastapi.tiangolo.com/",
    "https://owasp.org/www-project-top-ten/",
    "https://raw.githubusercontent.com/tiangolo/fastapi/master/README.md",
    "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/introduction.rst",
    "https://raw.githubusercontent.com/rust-lang/rust-by-example/master/src/hello.md",
    "https://raw.githubusercontent.com/golang/go/master/README.md",
]

DEFAULT_USER_AGENT = "OmegaSingularityBot/1.0 (https://github.com/coocdv-cmyk/ai-WORD; contact: local-research@example.org)"


class NightlyDevourerDaemon:
    def __init__(self, engine: Any, *, hours: float = 12.0, checkpoint_mins: float = 5.0,
                 checkpoint_docs: int = 200, max_home_fraction: float = 0.90,
                 curriculum: list[dict[str, str]] | None = None,
                 repos: list[str] | None = None,
                 wiki_base_url: str | None = None, transport: Any = None,
                 sleep_fn: Callable[[float], None] | None = None,
                 max_runs: int | None = None,
                 train_steps_per_checkpoint: int = 50,
                 evolve_every_mins: float = 5.0,
                 evolve_urls: list[str] | None = None):
        self.engine = engine
        self.hours = float(hours)
        self.checkpoint_mins = float(checkpoint_mins)
        self.checkpoint_docs = int(checkpoint_docs)
        self.max_home_fraction = float(max_home_fraction)
        self.curriculum = list(curriculum or DEFAULT_CURRICULUM)
        self.repos = list(repos or DEFAULT_REPOS)
        self.wiki_base_url = wiki_base_url
        self.transport = transport
        self.sleep_fn = sleep_fn or time.sleep
        self.max_runs = max_runs
        self.train_steps_per_checkpoint = max(0, int(train_steps_per_checkpoint))
        self.evolve_every_mins = float(evolve_every_mins)
        self.evolve_urls = list(evolve_urls or [])
        # disable network-heavy evolution automatically in mock-transport tests unless explicitly requested
        self.enable_evolution = transport is None
        self._arxiv_cooldown_until = 0.0
        self._used_topics: set[str] = set()

    def _home_bytes(self) -> int:
        try:
            return int(dir_size(self.engine.home))
        except Exception:
            return 0

    def _storage_guard(self) -> dict[str, Any]:
        limit = int(getattr(self.engine, "limit_bytes", 0) or 0)
        used = self._home_bytes()
        ratio = (used / limit) if limit else 0.0
        result = {"used_bytes": used, "limit_bytes": limit, "ratio": round(ratio, 4), "pruned": False}
        if limit and ratio >= self.max_home_fraction:
            try:
                pruned = self.engine.hg.prune_low_confidence(min_confidence=0.35, min_weight=1.0)
            except Exception as exc:
                pruned = {"error": str(exc)}
            result["pruned"] = True
            result["prune"] = pruned
            try:
                self.engine.save()
            except Exception:
                pass
            result["after_bytes"] = self._home_bytes()
        return result

    def _auto_train(self) -> dict[str, Any]:
        steps = int(getattr(self, "train_steps_per_checkpoint", 0) or 0)
        if steps <= 0:
            return {"ok": False, "skipped": "disabled"}
        try:
            text = self.engine._learned_text(limit_chars=120_000)
        except Exception:
            text = ""
        if not text or len(text.strip()) < 64:
            return {"ok": False, "skipped": "no_text"}
        try:
            # bounded/lightweight: small batch and few steps
            report = self.engine.train_lm(text=text, steps=steps, batch_size=32, lr=3e-3,
                                          eval_every=max(steps, 1), seed=123, val_fraction=0.1,
                                          max_bytes=120_000, fresh=False)
            return {"ok": bool(report.get("ok", True)), "steps": steps, "final_loss": report.get("final_loss"), "train_bytes": report.get("train_bytes")}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _compact_memory(self) -> dict[str, Any]:
        """Bounded holographic compaction: prune weak nodes/edges; optional zstd/zlib."""
        result: dict[str, Any] = {"ok": True}
        try:
            result["prune"] = self.engine.hg.prune_low_confidence(min_confidence=0.25, min_weight=1.0)
        except Exception as exc:
            result["prune_error"] = str(exc)
        # optional compression marker (zstandard if available, else zlib)
        try:
            import zstandard as zstd  # type: ignore
            result["compressor"] = "zstandard"
        except Exception:
            import zlib
            result["compressor"] = "zlib"
        return result

    def _checkpoint(self, reason: str) -> dict[str, Any]:
        guard = self._storage_guard()
        compact = self._compact_memory()
        train = self._auto_train()
        saved = None
        error = None
        try:
            saved = self.engine.save()
        except Exception as exc:
            error = str(exc)
        return {"reason": reason, "saved": saved, "error": error, "guard": guard, "compact": compact, "train": train, "at": utc_now()}

    def _consolidate_skills(self) -> dict[str, Any]:
        builtins = {
            "normalize_number": "def normalize_number(x):\n    try:\n        return float(x)\n    except Exception:\n        return 0.0\n",
            "safe_ratio": "def safe_ratio(a, b):\n    try:\n        b = float(b)\n        return float(a) / b if b else 0.0\n    except Exception:\n        return 0.0\n",
        }
        installed = []
        for name, code in builtins.items():
            try:
                rec = self.engine.skills.install(name, code, metadata={"source": "nightly_consolidation"})
                installed.append(rec.get("name"))
            except Exception:
                pass
        return {"installed": installed, "count": len(installed)}

    @staticmethod
    def _as_text(value: Any, default: str = "") -> str:
        if value is None:
            return default
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return " ".join(str(v) for v in value if v is not None)
        return str(value)

    def _learn_doc(self, doc: dict[str, Any], *, topic: str) -> None:
        if not isinstance(doc, dict):
            return
        self.engine.learn_text(
            self._as_text(doc.get("text"), ""),
            title=self._as_text(doc.get("title"), ""),
            source=self._as_text(doc.get("source"), "web"),
            url=self._as_text(doc.get("final_url") or doc.get("url"), ""),
            topic=self._as_text(topic, ""),
            lang_hint=self._as_text(doc.get("lang"), ""))

    def _fallback_arxiv(self, topic: str, *, lang: str = "en", max_results: int = 2) -> dict[str, Any]:
        # network fallback; when a mock transport is provided we skip to avoid mismatched mock routes
        if self.transport is not None:
            return {"ok": False, "fetched": 0, "skipped": "transport_provided"}
        # arXiv is English-first; do not send ar/zh/other non-en queries to arXiv
        if str(lang or "en").strip().lower() != "en":
            return {"ok": False, "fetched": 0, "skipped": "non_en"}
        now = time.monotonic()
        if now < float(getattr(self, "_arxiv_cooldown_until", 0.0) or 0.0):
            return {"ok": False, "fetched": 0, "skipped": "cooldown"}
        try:
            seeder = ArxivSeeder(user_agent=DEFAULT_USER_AGENT, timeout=12.0, max_results=max_results)
            items = seeder.search(topic, max_results=max_results)
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "Too Many Requests" in msg.lower():
                self._arxiv_cooldown_until = time.monotonic() + 30.0
                return {"ok": False, "fetched": 0, "error": msg, "cooldown_s": 30}
            return {"ok": False, "fetched": 0, "error": msg}
        fetched = 0
        errors = []
        for item in items:
            text = ((item.get("title") or "") + "\n\n" + (item.get("summary") or "")).strip()
            if not text:
                continue
            try:
                self._learn_doc({"title": item.get("title"), "text": text, "source": "arxiv",
                                 "url": item.get("url"), "final_url": item.get("url"), "lang": "en"}, topic=topic)
                fetched += 1
            except Exception as exc:
                errors.append(str(exc))
        return {"ok": fetched > 0, "fetched": fetched, "errors": errors, "items": len(items)}

    def _fallback_dissect_seed(self, topic: str, *, lang: str = "en") -> dict[str, Any]:
        """Dissect a tech seed page into design/code/API/knowledge (bounded)."""
        if self.transport is not None:
            return {"ok": False, "fetched": 0, "skipped": "transport_provided"}
        # pick a seed deterministically based on topic
        seeds = [u for u in FALLBACK_SEEDS if u.startswith("https://")]
        if not seeds:
            return {"ok": False, "fetched": 0, "skipped": "no_seeds"}
        idx = abs(hash((topic, lang))) % len(seeds)
        url = seeds[idx]
        try:
            res = self.engine.dissect_site(url, learn=True, install_skills=True, max_assets=4)
        except Exception as exc:
            return {"ok": False, "fetched": 0, "error": str(exc), "url": url}
        fetched = 1 if res.get("ok") else 0
        return {"ok": bool(res.get("ok")), "fetched": fetched, "url": url, "stats": res.get("stats"), "error": res.get("error")}

    def _fallback_swarm(self, topic: str, *, max_pages: int = 2) -> dict[str, Any]:
        # For real runs (no transport) use live seeds with follow_links. For tests with transport, skip
        # because mock routes won't match arbitrary seeds.
        if self.transport is not None:
            return {"ok": False, "fetched": 0, "skipped": "transport_provided"}
        seeds = list(FALLBACK_SEEDS[:6])
        # add a wikipedia page for the topic as a real seed (best-effort)
        safe = topic.replace(" ", "_")
        seeds.insert(0, f"https://en.wikipedia.org/wiki/{safe}")
        try:
            swarm = SwarmDevourer(user_agent=DEFAULT_USER_AGENT, max_pages=max_pages, max_depth=1,
                                  time_budget=20.0, follow_links=True, same_domain_only=False,
                                  self_seed=False, transport=None)
            result = swarm.crawl_sync(seeds, on_document=lambda doc: self._learn_doc(doc, topic=topic), query=topic)
        except Exception as exc:
            return {"ok": False, "fetched": 0, "error": str(exc)}
        raw_fetched = result.get("fetched")
        if isinstance(raw_fetched, list):
            fetched_count = len(raw_fetched)
        else:
            fetched_count = int(raw_fetched or 0)
        # SwarmDevourer reports use pages_fetched as the numeric count
        if not fetched_count:
            fetched_count = int(result.get("pages_fetched") or 0)
        errs = result.get("errors") or []
        return {"ok": fetched_count > 0, "fetched": fetched_count, "errors": errs[:10], "seeds": seeds[:3]}

    @staticmethod
    def _topic_key(topic: str, lang: str) -> str:
        return f"{(lang or '').strip().lower()}::{ ' '.join(str(topic or '').strip().lower().split()) }"

    def _discover_topics_from_engine(self, *, limit: int = 30) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        def add(topic: str, lang: str = "en", domain: str = "discovered") -> None:
            topic = " ".join(str(topic or "").strip().split())
            lang = (lang or "en").strip().lower() or "en"
            key = self._topic_key(topic, lang)
            if not topic or key in seen or key in self._used_topics:
                return
            # skip very short/noisy tokens
            if len(topic) < 3:
                return
            seen.add(key)
            out.append({"topic": topic[:120], "lang": lang, "domain": domain})

        hg = getattr(self.engine, "hg", None)
        if hg is None:
            return out
        # from recent document titles / topics
        for node in list(getattr(hg, "nodes", {}).values())[-400:]:
            kind = node.get("kind")
            data = node.get("data") or {}
            label = str(node.get("label") or "")
            if kind == "document":
                title = str(data.get("title") or label)
                lang = str(data.get("lang") or "en")
                add(title, lang, "doc")
            elif kind == "concept":
                if label.startswith("language:"):
                    continue
                add(label.replace("_", " "), "en", "concept")
            elif kind == "entity":
                add(label.replace("_", " "), "en", "entity")
            if len(out) >= limit:
                break
        # from claims (subjects/objects)
        if len(out) < limit:
            for node in list(getattr(hg, "nodes", {}).values())[-600:]:
                if node.get("kind") != "claim":
                    continue
                data = node.get("data") or {}
                for k in ("subject", "object"):
                    v = str(data.get(k) or "").strip()
                    if v:
                        add(v.replace("_", " "), "en", "claim")
                if len(out) >= limit:
                    break
        return out[:limit]

    def run(self, *, max_hours: float | None = None, max_runs: int | None = None,
            on_progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        hours = self.hours if max_hours is None else float(max_hours)
        runs_limit = self.max_runs if max_runs is None else max_runs
        start = time.monotonic()
        deadline = start + max(0.0, hours) * 3600.0
        next_checkpoint = start + max(0.1, self.checkpoint_mins) * 60.0
        next_evolve = start + max(0.001, self.evolve_every_mins) * 60.0
        docs_since_checkpoint = 0
        runs = 0
        errors: list[dict[str, Any]] = []
        checkpoints: list[dict[str, Any]] = []
        learned_docs = 0
        topics_seen: list[str] = []
        backoff = 1.0

        checkpoints.append(self._checkpoint("start"))

        queue: list[dict[str, str]] = list(self.curriculum)
        i = 0
        while time.monotonic() < deadline:
            if runs_limit is not None and runs >= int(runs_limit):
                break
            # pick next unused topic
            item = None
            attempts = 0
            while attempts < max(1, len(queue)) + 5:
                if not queue:
                    queue.extend(self._discover_topics_from_engine(limit=30))
                    if not queue:
                        # last resort: vary by domain using generic seeds
                        queue.extend([{"topic": f"open source {k}", "lang": "en", "domain": "discovered"} for k in ["python", "javascript", "rust", "sql", "security", "finance", "algorithms"]])
                cand = queue.pop(0)
                key = self._topic_key(cand.get("topic", ""), cand.get("lang", "en"))
                if key in self._used_topics:
                    attempts += 1
                    continue
                item = cand
                self._used_topics.add(key)
                break
            if item is None:
                # reset only as a bounded fallback but keep used set (prevents tight repeat loop)
                queue.extend(self._discover_topics_from_engine(limit=30))
                if not queue:
                    self.sleep_fn(2.0)
                continue
            i += 1
            topic = item.get("topic", "knowledge")
            lang = item.get("lang", "en")
            domain = item.get("domain", "")
            topics_seen.append(topic)
            fetched = 0
            last_error = None
            source_used = "wikipedia"
            try:
                dev = UniversalDevourer(user_agent=getattr(self.engine, "user_agent", DEFAULT_USER_AGENT), transport=self.transport)
                wiki = dev.devour_wikipedia_bulk(topics=[topic], languages=[lang], per_topic=25,
                                                 on_document=lambda doc, topic=topic: self._learn_doc(doc, topic=topic),
                                                 learn=True, base_url=self.wiki_base_url)
                raw_fetched = (wiki or {}).get("fetched")
                fetched = len(raw_fetched) if isinstance(raw_fetched, list) else int(raw_fetched or 0)
                wiki_errors = list((wiki or {}).get("errors") or [])
                # fallback to single-title mode when bulk yields nothing
                if fetched == 0:
                    wiki2 = dev.devour_wikipedia(topics=[topic], lang=lang, include_langlinks=True,
                                                 on_document=lambda doc, topic=topic: self._learn_doc(doc, topic=topic),
                                                 learn=True, max_titles=1, base_url=self.wiki_base_url)
                    raw2 = (wiki2 or {}).get("fetched")
                    fetched2 = len(raw2) if isinstance(raw2, list) else int(raw2 or 0)
                    if fetched2 > 0:
                        wiki = wiki2
                        fetched = fetched2
                    for err in ((wiki2 or {}).get("errors") or []):
                        wiki_errors.append(err)
                for err in wiki_errors:
                    errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "wikipedia", "error": str(err)})
                    last_error = str(err)

                # dynamic curiosity expansion: discover new topics from fetched docs/langlinks
                for doc in ((wiki or {}).get("documents") or [])[:10]:
                    if not isinstance(doc, dict):
                        continue
                    title = str(doc.get("title") or "").strip()
                    dlang = str(doc.get("lang") or lang).strip().lower()
                    if title:
                        queue.append({"topic": title, "lang": dlang, "domain": "wiki_discovered"})
                for ll in ((wiki or {}).get("langlinks") or [])[:15]:
                    if not isinstance(ll, dict):
                        continue
                    ll_lang = str(ll.get("lang") or "").strip().lower()
                    ll_title = str(ll.get("title") or "").strip()
                    if ll_lang and ll_title:
                        queue.append({"topic": ll_title, "lang": ll_lang, "domain": "langlink"})

                # Multi-source fallback when wikipedia yields nothing
                if fetched == 0:
                    ar = self._fallback_arxiv(topic, lang=lang, max_results=2)
                    ar_raw = ar.get("fetched")
                    ar_f = len(ar_raw) if isinstance(ar_raw, list) else int(ar_raw or 0)
                    if ar_f > 0:
                        fetched += ar_f
                        source_used = "arxiv"
                    for err in (ar.get("errors") or []):
                        errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "arxiv", "error": str(err)})
                        last_error = str(err)
                    if ar.get("error"):
                        errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "arxiv", "error": str(ar.get("error"))})
                        last_error = str(ar.get("error"))

                if fetched == 0:
                    sw = self._fallback_swarm(topic, max_pages=2)
                    sw_raw = sw.get("fetched")
                    sw_f = len(sw_raw) if isinstance(sw_raw, list) else int(sw_raw or 0)
                    if sw_f > 0:
                        fetched += sw_f
                        source_used = "swarm"
                    for err in (sw.get("errors") or []):
                        err_s = err.get("error") if isinstance(err, dict) else str(err)
                        errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "swarm", "error": str(err_s)})
                        last_error = str(err_s)
                    if sw.get("error"):
                        errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "swarm", "error": str(sw.get("error"))})
                        last_error = str(sw.get("error"))

                # technical cycles: dissect an open tech/project seed (full-repo/site layer extraction)
                if self.transport is None and domain in {"software", "security", "algorithms", "finance", "discovered", "wiki_discovered"}:
                    dx = self._fallback_dissect_seed(topic, lang=lang)
                    dx_f = int(dx.get("fetched") or 0)
                    if dx_f > 0:
                        fetched += dx_f
                        source_used = source_used + "+dissect"
                    if dx.get("error"):
                        errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "dissect", "error": str(dx.get("error"))})
                        last_error = str(dx.get("error"))

                learned_docs += fetched
                docs_since_checkpoint += fetched
                runs += 1
                backoff = 1.0

                # avoid busy-loop on empty cycles
                if fetched == 0:
                    self.sleep_fn(2.0 + random.random() * 2.0)

                if on_progress:
                    try:
                        on_progress({
                            "run": runs, "topic": topic, "lang": lang, "domain": domain,
                            "learned_docs": learned_docs, "fetched": fetched, "errors": len(errors),
                            "last_error": last_error, "source": source_used,
                        })
                    except Exception:
                        pass
            except Exception as exc:
                err_s = f"{type(exc).__name__}: {exc}"
                errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "loop", "error": err_s})
                last_error = err_s
                runs += 1
                if on_progress:
                    try:
                        on_progress({"run": runs, "topic": topic, "lang": lang, "learned_docs": learned_docs, "fetched": 0, "errors": len(errors), "last_error": last_error, "source": "error"})
                    except Exception:
                        pass
                self.sleep_fn(min(backoff, 30.0))
                backoff = min(backoff * 2.0, 60.0)

            if runs % 10 == 0:
                try:
                    self._consolidate_skills()
                except Exception:
                    pass

            now = time.monotonic()
            if docs_since_checkpoint >= self.checkpoint_docs or now >= next_checkpoint:
                checkpoints.append(self._checkpoint("periodic"))
                docs_since_checkpoint = 0
                next_checkpoint = now + max(0.1, self.checkpoint_mins) * 60.0

            if self.enable_evolution and now >= next_evolve:
                try:
                    evo = self.engine.evolve_once(topics=[topic], languages=[lang, "en"], urls=self.evolve_urls,
                                                  train_steps=self.train_steps_per_checkpoint)
                    checkpoints.append({"reason": "evolution", "at": utc_now(), "evolution": {"ok": evo.get("ok"), "skills": evo.get("skills")}})
                except Exception as exc:
                    errors.append({"at": utc_now(), "topic": topic, "lang": lang, "source": "evolution", "error": str(exc)})
                next_evolve = now + max(0.001, self.evolve_every_mins) * 60.0

            self.sleep_fn(0.0)

        checkpoints.append(self._checkpoint("end"))
        return {
            "ok": True,
            "started": None,
            "finished": utc_now(),
            "hours_requested": hours,
            "runs": runs,
            "learned_docs": learned_docs,
            "topics_seen": topics_seen[:200],
            "checkpoints": checkpoints,
            "checkpoint_count": len(checkpoints),
            "errors": errors[:100],
            "storage": self._storage_guard(),
            "consolidation": self._consolidate_skills(),
        }
