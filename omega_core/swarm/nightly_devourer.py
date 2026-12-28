"""Nightly long-running devourer daemon (bounded, checkpointed, CPU-only)."""
from __future__ import annotations

import random
import time
from typing import Any, Callable

from ..utils import dir_size, utc_now
from .universal_devourer import UniversalDevourer, WikipediaClient


DEFAULT_CURRICULUM: list[dict[str, str]] = [
    {"topic": "software engineering", "lang": "en", "domain": "software"},
    {"topic": "algorithm", "lang": "en", "domain": "algorithms"},
    {"topic": "physics", "lang": "en", "domain": "physics"},
    {"topic": "mathematics", "lang": "en", "domain": "math"},
    {"topic": "accounting", "lang": "en", "domain": "finance"},
    {"topic": "audit", "lang": "en", "domain": "finance"},
    {"topic": "medicine", "lang": "en", "domain": "medicine"},
    {"topic": "هندسة البرمجيات", "lang": "ar", "domain": "software"},
    {"topic": "الرياضيات", "lang": "ar", "domain": "math"},
    {"topic": "المحاسبة", "lang": "ar", "domain": "finance"},
    {"topic": "الطب", "lang": "ar", "domain": "medicine"},
    {"topic": "الفيزياء", "lang": "ar", "domain": "physics"},
    {"topic": "ازاي تتعلم البرمجة", "lang": "ar", "domain": "egyptian"},
    {"topic": "المذاكرة والذاكرة", "lang": "ar", "domain": "egyptian"},
    {"topic": "人工智能", "lang": "zh", "domain": "software"},
    {"topic": "数学", "lang": "zh", "domain": "math"},
]

DEFAULT_REPOS = [
    # small/public examples can be replaced by local paths; daemon accepts local dirs too
]


class NightlyDevourerDaemon:
    def __init__(self, engine: Any, *, hours: float = 12.0, checkpoint_mins: float = 15.0,
                 checkpoint_docs: int = 50, max_home_fraction: float = 0.90,
                 curriculum: list[dict[str, str]] | None = None,
                 repos: list[str] | None = None,
                 wiki_base_url: str | None = None, transport: Any = None,
                 sleep_fn: Callable[[float], None] | None = None,
                 max_runs: int | None = None):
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
            # prune low-confidence knowledge and save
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

    def _checkpoint(self, reason: str) -> dict[str, Any]:
        guard = self._storage_guard()
        saved = None
        error = None
        try:
            saved = self.engine.save()
        except Exception as exc:
            error = str(exc)
        return {"reason": reason, "saved": saved, "error": error, "guard": guard, "at": utc_now()}

    def _consolidate_skills(self) -> dict[str, Any]:
        # bounded consolidation: ensure a few safe built-in utility skills exist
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
                # already exists or rejected; ignore
                pass
        return {"installed": installed, "count": len(installed)}

    def run(self, *, max_hours: float | None = None, max_runs: int | None = None,
            on_progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        hours = self.hours if max_hours is None else float(max_hours)
        runs_limit = self.max_runs if max_runs is None else max_runs
        start = time.monotonic()
        deadline = start + max(0.0, hours) * 3600.0
        next_checkpoint = start + max(0.1, self.checkpoint_mins) * 60.0
        docs_since_checkpoint = 0
        runs = 0
        errors: list[dict[str, Any]] = []
        checkpoints: list[dict[str, Any]] = []
        learned_docs = 0
        topics_seen: list[str] = []
        backoff = 1.0

        # initial checkpoint/guard
        checkpoints.append(self._checkpoint("start"))

        i = 0
        while time.monotonic() < deadline:
            if runs_limit is not None and runs >= int(runs_limit):
                break
            item = self.curriculum[i % len(self.curriculum)]
            i += 1
            topic = item.get("topic", "knowledge")
            lang = item.get("lang", "en")
            domain = item.get("domain", "")
            topics_seen.append(topic)
            try:
                dev = UniversalDevourer(user_agent=getattr(self.engine, "user_agent", "OmegaCore/1.0"), transport=self.transport)
                wiki = dev.devour_wikipedia(topics=[topic], lang=lang, include_langlinks=True,
                                            on_document=lambda doc: self.engine.learn_text(
                                                doc.get("text", ""), title=doc.get("title", ""), source=doc.get("source", "wikipedia"),
                                                url=doc.get("final_url") or doc.get("url", ""), topic=topic, lang_hint=doc.get("lang")),
                                            learn=True, max_titles=1, base_url=self.wiki_base_url)
                fetched = int(wiki.get("fetched") or 0)
                learned_docs += fetched
                docs_since_checkpoint += fetched
                runs += 1
                backoff = 1.0
                if on_progress:
                    try:
                        on_progress({"run": runs, "topic": topic, "lang": lang, "learned_docs": learned_docs, "fetched": fetched, "errors": len(errors)})
                    except Exception:
                        pass
            except Exception as exc:
                errors.append({"at": utc_now(), "topic": topic, "lang": lang, "error": str(exc)})
                # exponential backoff but keep running
                self.sleep_fn(min(backoff, 30.0))
                backoff = min(backoff * 2.0, 60.0)
                runs += 1
                # continue loop
            # periodic consolidation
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

            # be polite/tiny sleep to avoid hot loop in tests
            self.sleep_fn(0.0)

        # final checkpoint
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
